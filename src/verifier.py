"""
Step 4: the VERIFIER - an independent second opinion, and the agreement gate
that bounds every autonomous action.

Why a second model at all, rather than just a lower/higher threshold on the
detector? Because a threshold on one model cannot tell you WHY it is unsure.
A single model's 0.5 probability is indistinguishable from a 0.5 produced on a
kind of traffic the model has simply never seen. Two models trained on
different information fail differently:

  - the DETECTOR (XGBoost) is SUPERVISED. It knows what past fraud looked
    like. It generalises badly to fraud patterns that did not exist in train.
  - the VERIFIER (Isolation Forest) is UNSUPERVISED and never sees a single
    label. It only knows what NORMAL traffic looks like. A brand-new attack
    pattern is invisible to the detector but structurally anomalous here.

So they are not two fraud models. One asks "does this look like known fraud?",
the other asks "does this look like anything we normally see?".

THE AGREEMENT GATE - this is the bound on autonomy:

    detector HIGH  &  verifier ANOMALOUS   ->  AUTO_BLOCK
    detector LOW   &  verifier NORMAL      ->  AUTO_ALLOW
    they disagree                          ->  ESCALATE_TO_REVIEW

A disagreement is NEVER resolved by trusting whichever model we like better.
Doing that would make the second model decorative - it would change no
outcome, and the system would be a one-model auto-blocker wearing a costume.
Disagreement is treated as what it actually is: evidence that the automation
is outside the region where it has earned the right to act alone, so a human
decides. That is the entire safety argument, and it is why the escalation
band is a feature and not an inefficiency.

DEFENSE-ONLY: this module decides when NOT to act autonomously. It contains
nothing that assists in evading detection.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from . import config
from .features import FeatureEngineer, load_raw, temporal_split

AUTO_BLOCK = "AUTO_BLOCK"
AUTO_ALLOW = "AUTO_ALLOW"
ESCALATE = "ESCALATE_TO_REVIEW"


@dataclass
class Decision:
    action: str
    detector_score: float
    detector_high: bool
    verifier_score: float          # normalised anomaly score, higher = weirder
    verifier_anomalous: bool
    agreement: bool
    reason: str


class Verifier:
    """Isolation Forest + the agreement gate. Trained WITHOUT labels."""

    def __init__(self, detector_threshold: float) -> None:
        self.detector_threshold = float(detector_threshold)
        self.model: IsolationForest | None = None
        self.anomaly_cutoff: float = 0.0     # raw score_samples cutoff, from TRAIN
        self.score_min: float = 0.0
        self.score_max: float = 1.0

    # ------------------------------------------------------------------ fit
    def fit(self, X_train_filled: pd.DataFrame) -> "Verifier":
        """
        Fit on the training features ONLY - and deliberately without y.

        Note we fit on ALL training traffic, not on the legitimate subset.
        Filtering to y==0 would smuggle the labels back in through the back
        door and destroy the independence that makes the agreement gate
        meaningful. At ~3.5% contamination the forest's notion of "normal" is
        dominated by legitimate traffic anyway.
        """
        self.model = IsolationForest(
            n_estimators=config.ISOLATION_FOREST_ESTIMATORS,
            max_samples=config.ISOLATION_FOREST_MAX_SAMPLES,
            contamination=config.ISOLATION_FOREST_CONTAMINATION,
            random_state=config.RANDOM_SEED,
            n_jobs=-1,
        )
        self.model.fit(X_train_filled)

        raw = self.model.score_samples(X_train_filled)   # higher = more normal
        # Cutoff is a quantile of the TRAIN distribution, so the escalation
        # volume is predictable in production rather than drifting with batch.
        self.anomaly_cutoff = float(
            np.quantile(raw, 1.0 - config.VERIFIER_ANOMALY_QUANTILE))
        self.score_min, self.score_max = float(raw.min()), float(raw.max())
        return self

    # ------------------------------------------------------------- scoring
    def anomaly_score(self, X_filled: pd.DataFrame) -> np.ndarray:
        """Normalised to [0,1] where 1 = maximally anomalous, for the UI."""
        raw = self.model.score_samples(X_filled)
        span = max(self.score_max - self.score_min, 1e-9)
        return np.clip(1.0 - (raw - self.score_min) / span, 0.0, 1.0)

    def is_anomalous(self, X_filled: pd.DataFrame) -> np.ndarray:
        return self.model.score_samples(X_filled) <= self.anomaly_cutoff

    # ------------------------------------------------------- agreement gate
    def decide(self, detector_scores: np.ndarray, X_filled: pd.DataFrame) -> list[Decision]:
        det = np.asarray(detector_scores, dtype=float)
        det_high = det >= self.detector_threshold
        anom = self.is_anomalous(X_filled)
        norm = self.anomaly_score(X_filled)

        out: list[Decision] = []
        for i in range(len(det)):
            dh, an = bool(det_high[i]), bool(anom[i])
            if dh and an:
                action, agree = AUTO_BLOCK, True
                reason = ("Both models agree this is high risk: the supervised "
                          "detector matches known fraud patterns AND the "
                          "unsupervised verifier finds it structurally anomalous.")
            elif not dh and not an:
                action, agree = AUTO_ALLOW, True
                reason = ("Both models agree this is low risk: it does not match "
                          "known fraud patterns and looks structurally ordinary.")
            elif dh and not an:
                action, agree = ESCALATE, False
                reason = ("DISAGREEMENT: the detector matches this to known fraud, "
                          "but the verifier finds it structurally ordinary. Could be "
                          "a detector false positive on an unusual-but-legitimate "
                          "customer. Not auto-blocking on one model's word.")
            else:
                action, agree = ESCALATE, False
                reason = ("DISAGREEMENT: the verifier finds this structurally "
                          "anomalous, but the detector does not match it to any "
                          "known fraud pattern. This is what a NOVEL attack looks "
                          "like before it is in the training data. Not auto-allowing "
                          "on one model's word.")
            out.append(Decision(
                action=action,
                detector_score=float(det[i]),
                detector_high=dh,
                verifier_score=float(norm[i]),
                verifier_anomalous=an,
                agreement=agree,
                reason=reason,
            ))
        return out


def main() -> None:
    config.ensure_dirs()
    print("=" * 74)
    print("STEP 4  VERIFIER  |  Isolation Forest (no labels) + agreement gate")
    print("=" * 74)

    report = json.load(open(config.DETECTOR_REPORT_PATH))
    threshold = report["threshold"]["deployed"]

    df = load_raw()
    train_df, test_df, _ = temporal_split(df)
    fe: FeatureEngineer = joblib.load(config.FEATURES_PATH)

    X_train = fe.fill_for_sklearn(fe.transform(train_df))
    X_test = fe.fill_for_sklearn(fe.transform(test_df))

    # Instantiate via the PACKAGE module, not the local class object. Running
    # this file as `python -m src.verifier` makes __name__ == "__main__", so a
    # locally-constructed Verifier pickles as `__main__.Verifier` and then
    # fails to load anywhere else (the API hit exactly this). Importing the
    # module by name gives the class its real `src.verifier.Verifier` identity.
    import importlib
    VerifierCls = importlib.import_module("src.verifier").Verifier
    ver = VerifierCls(detector_threshold=threshold).fit(X_train)
    print(f"  fitted on {len(X_train):,} training rows, {X_train.shape[1]} features, "
          f"WITHOUT labels")
    print(f"  contamination={config.ISOLATION_FOREST_CONTAMINATION} | "
          f"anomaly cutoff at train quantile {1 - config.VERIFIER_ANOMALY_QUANTILE:.2f}")

    # Reuse the detector scores cached by step 3 so both steps report on
    # exactly the same held-out rows.
    scores = pd.read_csv(f"{config.MODELS_DIR}/test_scores.csv")
    assert (scores["TransactionID"].to_numpy() == test_df["TransactionID"].to_numpy()).all()
    det_scores = scores["detector_score"].to_numpy()
    y_test = scores["isFraud"].to_numpy()
    amounts = scores["amount_inr"].to_numpy()

    decisions = ver.decide(det_scores, X_test)
    actions = np.array([d.action for d in decisions])

    # ---------------------------------------------- INDEPENDENCE OF SIGNALS
    ver_norm = ver.anomaly_score(X_test)
    corr = float(np.corrcoef(det_scores, ver_norm)[0, 1])
    print(f"\n  correlation(detector, verifier) = {corr:.3f}")
    print("  (low correlation is the POINT - two models that agree on everything")
    print("   give no extra safety. This is the evidence they are independent.)")

    # ----------------------------------------- fraud rate per action bucket
    print("\n" + "-" * 74)
    print("  FRAUD RATE PER ACTION BUCKET (held-out test set)")
    print("-" * 74)
    print(f"  {'action':<22}{'count':>9}{'share':>9}{'fraud rate':>13}{'lift':>8}"
          f"{'fraud value at risk':>22}")
    base_rate = y_test.mean()
    bucket_stats = {}
    for act in (AUTO_BLOCK, ESCALATE, AUTO_ALLOW):
        m = actions == act
        n = int(m.sum())
        rate = float(y_test[m].mean()) if n else 0.0
        val = float(amounts[m & (y_test == 1)].sum())
        bucket_stats[act] = {"count": n, "share": n / len(actions),
                             "fraud_rate": rate, "lift": rate / base_rate if base_rate else 0,
                             "fraud_value_inr": val}
        print(f"  {act:<22}{n:>9,}{n / len(actions):>8.1%}{rate:>13.2%}"
              f"{rate / base_rate if base_rate else 0:>7.1f}x"
              f"{'Rs ' + format(val, ',.0f'):>22}")
    print(f"  {'(overall)':<22}{len(actions):>9,}{1.0:>8.1%}{base_rate:>13.2%}{1.0:>7.1f}x")

    # ------------------------------------------------------- CALIBRATION GATE
    blk = bucket_stats[AUTO_BLOCK]["fraud_rate"]
    alw = bucket_stats[AUTO_ALLOW]["fraud_rate"]
    esc = bucket_stats[ESCALATE]["fraud_rate"]
    print("\n  CALIBRATION GATE (must pass before wiring the pipeline):")
    ok_order = blk > esc > alw
    print(f"    AUTO_BLOCK {blk:.2%} > ESCALATE {esc:.2%} > AUTO_ALLOW {alw:.2%}"
          f"  ->  {'PASS' if ok_order else 'FAIL'}")
    ratio = blk / alw if alw > 0 else float("inf")
    print(f"    AUTO_BLOCK bucket is {ratio:.1f}x more fraudulent than AUTO_ALLOW"
          f"  ->  {'PASS' if ratio >= 5 else 'FAIL'}")
    esc_rate = bucket_stats[ESCALATE]["share"]
    print(f"    escalation rate {esc_rate:.1%} of traffic"
          f"  ->  {'PASS' if esc_rate < 0.25 else 'REVIEW - too much human load'}")

    if not (ok_order and ratio >= 5):
        raise SystemExit(
            "Verifier calibration FAILED. Fix thresholds here before step 5 - "
            "the agreement gate is meaningless if the buckets are not separated.")

    # ------------------------------- what the gate changes vs detector alone
    det_alone_block = det_scores >= threshold
    gate_block = actions == AUTO_BLOCK
    softened = det_alone_block & ~gate_block          # would have blocked, now escalated
    print("\n  WHAT THE GATE CHANGES vs THE DETECTOR ACTING ALONE:")
    print(f"    detector alone would auto-block : {int(det_alone_block.sum()):,} "
          f"({det_alone_block.mean():.1%} of traffic)")
    print(f"    with the agreement gate         : {int(gate_block.sum()):,} "
          f"({gate_block.mean():.1%} of traffic)")
    print(f"    downgraded to human review      : {int(softened.sum()):,}")
    print(f"      of those, actually legitimate : {int((softened & (y_test == 0)).sum()):,} "
          f"(false positives the gate caught before they hit a customer)")
    print(f"      of those, actually fraud      : {int((softened & (y_test == 1)).sum()):,} "
          f"(still stopped - a human reviews them, they are not allowed through)")

    joblib.dump(ver, config.VERIFIER_PATH)
    with open(config.VERIFIER_REPORT_PATH, "w") as f:
        json.dump({
            "detector_threshold": threshold,
            "contamination": config.ISOLATION_FOREST_CONTAMINATION,
            "anomaly_quantile": config.VERIFIER_ANOMALY_QUANTILE,
            "detector_verifier_correlation": corr,
            "base_fraud_rate": float(base_rate),
            "buckets": bucket_stats,
            "detector_alone_block_count": int(det_alone_block.sum()),
            "gated_block_count": int(gate_block.sum()),
            "downgraded_to_review": int(softened.sum()),
            "downgraded_legit": int((softened & (y_test == 0)).sum()),
            "downgraded_fraud": int((softened & (y_test == 1)).sum()),
        }, f, indent=2)

    # Cache the actions so the pipeline and evaluator agree row-for-row.
    scores["verifier_score"] = ver_norm
    scores["verifier_anomalous"] = ver.is_anomalous(X_test)
    scores["action"] = actions
    scores.to_csv(f"{config.MODELS_DIR}/test_scores.csv", index=False)

    print(f"\n  saved: {config.VERIFIER_PATH}")
    print(f"  saved: {config.VERIFIER_REPORT_PATH}")


if __name__ == "__main__":
    main()
