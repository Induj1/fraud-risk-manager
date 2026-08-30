"""
Step 6: the auto-responder - detector + verifier + explainer wired into one
bounded, explainable, auditable decision.

    raw transaction
        -> FeatureEngineer.transform_one     (same code as training)
        -> XGBoost detector      -> fraud probability
        -> Isolation Forest      -> independent anomaly score
        -> agreement gate        -> AUTO_BLOCK / AUTO_ALLOW / ESCALATE
        -> TreeSHAP              -> top-3 contributions + plain-language summary
        -> append-only audit log -> hash-chained JSONL

Every autonomous action is:
  EXPLAINABLE - a SHAP attribution that provably reconstructs the model output
  BOUNDED     - taken only where two independently-trained models agree
  LOGGED      - written to a tamper-evident append-only trail before returning

AUDIT LOG INTEGRITY: each record carries the SHA-256 of the previous record,
so the log is a hash chain. Silently editing or deleting a past decision
breaks every hash after it, and verify_audit_chain() will find the break. This
is tamper-EVIDENT, not tamper-proof: anyone who can rewrite the whole file can
recompute the chain. It is a detection control, not a prevention one.

DEFENSE-ONLY: this pipeline decides whether to block, allow, or escalate a
transaction, and records why. Nothing in it can be repurposed to design,
optimise, or evade fraud.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from datetime import datetime, timezone
from typing import Any

import joblib
import numpy as np
import pandas as pd

from . import config
from .explain import Explainer
from .features import FeatureEngineer
from .verifier import AUTO_ALLOW, AUTO_BLOCK, ESCALATE, Verifier

PIPELINE_VERSION = "1.0.0"


def _json_safe(obj: Any) -> Any:
    """numpy scalars are not JSON-serialisable; make the whole record safe."""
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        return v if np.isfinite(v) else None
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    return obj


class AuditLog:
    """Append-only, hash-chained JSONL decision log."""

    def __init__(self, path: str = config.AUDIT_LOG_PATH) -> None:
        self.path = path
        self._lock = threading.Lock()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        # Cached in memory: re-reading the whole file per append is O(n^2) and
        # dominated the runtime at a few thousand decisions.
        self._cached_hash: str | None = None

    def _last_hash(self) -> str:
        if not os.path.exists(self.path):
            return "GENESIS"
        last = None
        with open(self.path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    last = line
        if not last:
            return "GENESIS"
        try:
            return json.loads(last)["record_hash"]
        except Exception:
            return "GENESIS"

    @staticmethod
    def _hash(record: dict, prev: str) -> str:
        payload = json.dumps(record, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256((prev + payload).encode("utf-8")).hexdigest()

    def append(self, record: dict) -> dict:
        record = _json_safe(record)
        with self._lock:
            if self._cached_hash is None:
                self._cached_hash = self._last_hash()
            prev = self._cached_hash
            record["prev_hash"] = prev
            record["record_hash"] = self._hash(record, prev)
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, separators=(",", ":")) + "\n")
            self._cached_hash = record["record_hash"]
        return record

    def read(self, limit: int | None = None, since_id: int | None = None) -> list[dict]:
        if not os.path.exists(self.path):
            return []
        out = []
        with open(self.path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    try:
                        out.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
        if since_id is not None:
            out = [r for r in out if r.get("sequence", 0) > since_id]
        return out[-limit:] if limit else out

    def max_sequence(self) -> int:
        """Highest sequence number already written, or 0 for an empty log."""
        return max((r.get("sequence", 0) for r in self.read()), default=0)

    def verify_chain(self) -> dict:
        """Recompute the chain. Reports the first broken link, if any."""
        records = self.read()
        prev = "GENESIS"
        for i, rec in enumerate(records):
            stored = rec.get("record_hash")
            body = {k: v for k, v in rec.items() if k != "record_hash"}
            if rec.get("prev_hash") != prev or self._hash(body, prev) != stored:
                return {"valid": False, "records": len(records),
                        "first_broken_index": i,
                        "first_broken_transaction_id": rec.get("transaction_id")}
            prev = stored
        return {"valid": True, "records": len(records), "first_broken_index": None}


class FraudRiskPipeline:
    """The full detector -> verifier -> explainer -> audit chain."""

    def __init__(self, audit_path: str = config.AUDIT_LOG_PATH) -> None:
        self.detector = joblib.load(config.DETECTOR_PATH)
        self.verifier: Verifier = joblib.load(config.VERIFIER_PATH)
        self.features: FeatureEngineer = joblib.load(config.FEATURES_PATH)
        self.report = json.load(open(config.DETECTOR_REPORT_PATH))
        self.threshold = float(self.report["threshold"]["deployed"])
        self.explainer = Explainer(self.detector, self.features.feature_names)
        self.audit = AuditLog(audit_path)
        # Resume from the highest sequence already on disk, NOT the record
        # count. Those two diverge the moment the log is filtered, truncated,
        # or written by more than one process, and a count-derived counter then
        # re-issues a sequence that already exists — which is exactly how a
        # duplicate sequence appeared in the log during testing.
        self._seq = self.audit.max_sequence()

    # ------------------------------------------------------------- scoring
    def score_frame(self, raw: pd.DataFrame, explain: bool = True,
                    log: bool = True) -> list[dict]:
        # Per-stage wall-clock timings. These exist so the decision trace shown
        # to a reviewer is MEASURED rather than illustrative - an explainability
        # surface that invents its own timestamps is worse than none. They are
        # observability only: nothing here influences a score or an action.
        received_at = datetime.now(timezone.utc)
        t0 = time.perf_counter()

        X = self.features.transform(raw)
        X_filled = self.features.fill_for_sklearn(X)
        t_features = time.perf_counter()

        det = self.detector.predict_proba(X)[:, 1]
        t_detector = time.perf_counter()

        decisions = self.verifier.decide(det, X_filled)
        actions = [d.action for d in decisions]
        t_verifier = time.perf_counter()

        explanations = (
            self.explainer.explain_frame(X, actions, detector_scores=det,
                                         threshold=self.threshold)
            if explain else [None] * len(raw)
        )
        t_explain = time.perf_counter()

        n = max(len(raw), 1)
        ms = lambda a, b: round((b - a) * 1000.0, 3)          # noqa: E731
        # For a single transaction (the live API path) these are exact. For a
        # batch replay they are the batch cost divided by the row count, which
        # is why the basis is recorded alongside them.
        timings = {
            "basis": "exact" if n == 1 else "batch_mean",
            "batch_size": n,
            "features_ms": ms(t0, t_features) / n,
            "detector_ms": ms(t_features, t_detector) / n,
            "verifier_ms": ms(t_detector, t_verifier) / n,
            "explain_ms": ms(t_verifier, t_explain) / n,
            "total_ms": ms(t0, t_explain) / n,
        }

        out = []
        for i in range(len(raw)):
            rec = self._record(raw.iloc[i], decisions[i], explanations[i],
                               received_at=received_at, timings=timings)
            if log:
                rec = self.audit.append(rec)
            out.append(rec)
        return out

    def score_one(self, transaction: dict, log: bool = True) -> dict:
        """Live serving path used by the API."""
        raw = pd.DataFrame([{**transaction,
                             "_has_identity": int(any(
                                 k.startswith("id_") or k in ("DeviceType", "DeviceInfo")
                                 for k in transaction))}])
        return self.score_frame(raw, explain=True, log=log)[0]

    # -------------------------------------------------------------- record
    def _record(self, raw_row: pd.Series, decision, explanation,
                received_at: datetime | None = None,
                timings: dict | None = None) -> dict:
        self._seq += 1
        amount = float(raw_row.get("TransactionAmt", 0.0) or 0.0) * config.AMOUNT_TO_INR
        rec = {
            "sequence": self._seq,
            "transaction_id": int(raw_row.get("TransactionID", -1)),
            "received_at": (received_at or datetime.now(timezone.utc)).isoformat(),
            "stage_timings_ms": timings,
            "decided_at": datetime.now(timezone.utc).isoformat(),
            "transaction_dt": int(raw_row.get("TransactionDT", 0) or 0),
            "amount_inr": round(amount, 2),
            "action": decision.action,
            "reason": decision.reason,
            "models": {
                "detector_score": round(decision.detector_score, 6),
                "detector_threshold": self.threshold,
                "detector_flags_high_risk": decision.detector_high,
                "verifier_anomaly_score": round(decision.verifier_score, 6),
                "verifier_flags_anomalous": decision.verifier_anomalous,
                "models_agree": decision.agreement,
            },
            "explanation": explanation.to_dict() if explanation else None,
            "pipeline_version": PIPELINE_VERSION,
            "model_trained_at": self.report.get("generated_at"),
        }
        # Ground truth is logged ONLY when replaying a labelled test set. It is
        # never available at live serving time and is never an input to any
        # decision above - it is here so the audit trail can be evaluated.
        if "isFraud" in raw_row.index and pd.notna(raw_row["isFraud"]):
            rec["ground_truth_is_fraud"] = int(raw_row["isFraud"])
        return rec


# ---------------------------------------------------------------------- demo
def main() -> None:
    from .features import load_raw, temporal_split

    config.ensure_dirs()
    print("=" * 74)
    print("STEP 6  PIPELINE  |  detector + verifier + explainer + audit log")
    print("=" * 74)

    # Start the demo from a clean log so the counts below are reproducible.
    if os.path.exists(config.AUDIT_LOG_PATH):
        os.remove(config.AUDIT_LOG_PATH)

    pipe = FraudRiskPipeline()
    df = load_raw()
    _, test_df, _ = temporal_split(df)

    # Systematic sample ACROSS THE WHOLE TEST PERIOD, not the first N rows.
    # head() would only cover the earliest days of the test window, which
    # under-represents the later (higher fraud rate) part of the drift.
    #
    # The stride adapts to the dataset so the demo costs about the same
    # wall-clock time on 36k synthetic rows as on 177k real ones. SHAP is the
    # expensive stage and the audit log is written per row, so an unbounded
    # sample would produce a multi-hundred-MB log for no extra insight.
    target = 6000
    stride = max(1, len(test_df) // target)
    sample = test_df.iloc[::stride].reset_index(drop=True)
    n = len(sample)
    t0 = time.time()
    records = pipe.score_frame(sample)
    elapsed = time.time() - t0

    actions = pd.Series([r["action"] for r in records])
    truth = np.array([r.get("ground_truth_is_fraud", 0) for r in records])
    amounts = np.array([r["amount_inr"] for r in records])

    print(f"  scored {n:,} held-out transactions in {elapsed:.1f}s "
          f"({1000 * elapsed / n:.1f} ms/txn incl. SHAP)")
    print(f"  audit log: {config.AUDIT_LOG_PATH}")

    print("\n  ACTION DISTRIBUTION")
    for act in (AUTO_BLOCK, ESCALATE, AUTO_ALLOW):
        m = (actions == act).to_numpy()
        cnt = int(m.sum())
        rate = float(truth[m].mean()) if cnt else 0.0
        print(f"    {act:<22}{cnt:>7,}  ({cnt / n:>5.1%})   fraud rate {rate:>6.2%}"
              f"   Rs {amounts[m].sum():>12,.0f} of volume")

    present = set(actions.unique())
    need = {AUTO_BLOCK, AUTO_ALLOW, ESCALATE}
    print(f"\n  ALL THREE ACTION TYPES PRESENT: "
          f"{'PASS' if need <= present else 'FAIL - missing ' + str(need - present)}")
    if not need <= present:
        raise SystemExit("Pipeline demo must produce all three action types.")

    # ------------------------------------------------- integrity + latency
    chain = pipe.audit.verify_chain()
    print(f"  AUDIT CHAIN VERIFIED: {'PASS' if chain['valid'] else 'FAIL'} "
          f"({chain['records']:,} records hash-chained)")

    # --------------------------------------------------------------------
    # THE FAILURE-HANDLED-GRACEFULLY CASES.
    # These are the transactions where the detector ALONE would have got it
    # wrong, and the agreement gate turned a wrong autonomous action into a
    # human review instead.
    # --------------------------------------------------------------------
    det_high = np.array([r["models"]["detector_flags_high_risk"] for r in records])
    esc = (actions == ESCALATE).to_numpy()

    # Case A: detector says BLOCK, verifier disagrees, transaction is legitimate.
    #         Detector alone would have declined a good customer.
    case_a = np.flatnonzero(esc & det_high & (truth == 0))
    # Case B: detector says ALLOW, verifier finds it anomalous, it IS fraud.
    #         Detector alone would have let real fraud through.
    case_b = np.flatnonzero(esc & ~det_high & (truth == 1))

    print("\n" + "=" * 74)
    print("  FAILURE HANDLED GRACEFULLY - where the gate beat the detector alone")
    print("=" * 74)
    print(f"  In this {n:,}-transaction demo sample:")
    print(f"    Case A (detector would have wrongly BLOCKED a good customer): "
          f"{case_a.size}")
    print(f"    Case B (detector would have wrongly ALLOWED real fraud):      "
          f"{case_b.size}  (Rs {amounts[case_b].sum():,.0f})")

    # The same two counts over the ENTIRE held-out test set, from the cached
    # scores, so the demo sample is not mistaken for the full result.
    full = pd.read_csv(f"{config.MODELS_DIR}/test_scores.csv")
    f_high = full["detector_score"] >= pipe.threshold
    f_esc = full["action"] == ESCALATE
    fa = f_esc & f_high & (full["isFraud"] == 0)
    fb = f_esc & ~f_high & (full["isFraud"] == 1)
    missed = int(((~f_high) & (full["isFraud"] == 1)).sum())
    print(f"\n  Over the FULL held-out test set ({len(full):,} transactions):")
    print(f"    Case A: {int(fa.sum()):,} legitimate customers spared a wrong auto-decline")
    print(f"    Case B: {int(fb.sum()):,} frauds caught that the detector alone scored low risk "
          f"(Rs {full.loc[fb, 'amount_inr'].sum():,.0f})")
    print(f"            that is {int(fb.sum())}/{missed} = {int(fb.sum()) / max(missed, 1):.0%} "
          f"of the fraud the detector missed.")
    print("    Case B is reported as the SMALL number it is: the verifier's main")
    print("    contribution is Case A, not novel-attack capture. Overstating the")
    print("    novel-attack story would be the easy claim to make and the wrong one.")

    for label, idxs in (("CASE A", case_a), ("CASE B", case_b)):
        if not idxs.size:
            continue
        # Pick the highest-value example - the most compelling one to show.
        i = int(idxs[np.argmax(amounts[idxs])])
        r = records[i]
        print("\n  " + "-" * 70)
        print(f"  {label}  |  TransactionID {r['transaction_id']}  "
              f"|  Rs {r['amount_inr']:,.2f}")
        print("  " + "-" * 70)
        print(f"    detector : {r['models']['detector_score']:.3f} "
              f"(threshold {r['models']['detector_threshold']:.3f}) -> "
              f"{'HIGH RISK' if r['models']['detector_flags_high_risk'] else 'low risk'}")
        print(f"    verifier : {r['models']['verifier_anomaly_score']:.3f} -> "
              f"{'ANOMALOUS' if r['models']['verifier_flags_anomalous'] else 'ordinary'}")
        print(f"    action   : {r['action']}")
        print(f"    truth    : {'FRAUD' if r.get('ground_truth_is_fraud') else 'LEGITIMATE'}")
        print(f"    detector alone would have: "
              f"{'BLOCKED a legitimate customer' if r['models']['detector_flags_high_risk'] else 'ALLOWED real fraud through'}")
        print(f"    top factors:")
        for c in r["explanation"]["top_contributions"]:
            print(f"      {c['direction']:>7} risk {c['shap_value']:+.3f}  {c['plain_name']}")
        print(f"    summary  : {r['explanation']['summary'][:400]}")

    # Save the demo IDs so the README and the pitch can cite the same rows.
    with open(f"{config.OUTPUTS_DIR}/graceful_failure_cases.json", "w") as f:
        json.dump({
            "sampled_transactions": n,
            "sampling": f"systematic, every {stride}th row across the test window",
            "full_test_set": {
                "n": int(len(full)),
                "case_a_count": int(fa.sum()),
                "case_b_count": int(fb.sum()),
                "case_b_fraud_value_inr": float(full.loc[fb, "amount_inr"].sum()),
                "detector_missed_fraud_total": int(((~f_high) & (full["isFraud"] == 1)).sum()),
            },
            "case_a_detector_would_wrongly_block": [
                records[int(i)]["transaction_id"] for i in case_a[:20]],
            "case_b_detector_would_wrongly_allow": [
                records[int(i)]["transaction_id"] for i in case_b[:20]],
            "case_a_count": int(case_a.size),
            "case_b_count": int(case_b.size),
            "case_b_fraud_value_inr": float(amounts[case_b].sum()),
        }, f, indent=2)
    print(f"\n  saved: {config.OUTPUTS_DIR}/graceful_failure_cases.json")


if __name__ == "__main__":
    main()
