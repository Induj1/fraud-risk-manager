"""
Step 5: per-decision explanations from SHAP.

Every flagged or escalated transaction gets an explanation naming the top-K
features that actually drove the model's output, with the direction and
magnitude of each contribution, computed with TreeSHAP over the same tree
ensemble that produced the score.

Two engineering notes:

1. TreeExplainer is built with feature_perturbation="tree_path_dependent".
   The default "interventional" mode requires a background dataset and can
   raise a categorical-split incompatibility error against XGBoost models.
   Path-dependent mode reads the tree structure directly, needs no background
   data, and is exact for this model class.

2. SHAP values here are in LOG-ODDS space (the margin), not probability. A
   contribution of +1.4 means that feature pushed the log-odds of fraud up by
   1.4. We report them as relative contributions so the language stays honest
   and does not imply a probability change we did not compute.

================================================================================
CONSTRAINT ON LANGUAGE GENERATION - READ BEFORE MODIFYING
================================================================================
The plain-language summary is generated DETERMINISTICALLY from the computed
SHAP output by `narrate()` below. There is no model in that path.

An optional LLM rephrasing hook (`llm_polish`) exists and is DISABLED BY
DEFAULT. If it is ever enabled, the LLM's job is STRICTLY to rephrase the
already-computed SHAP findings into a smoother sentence. It must NEVER:

    - introduce a feature that is not in the SHAP top-K,
    - introduce a reason, cause, or claim not present in the SHAP output,
    - change the direction (raised / lowered risk) of any contribution,
    - change, round, or invent any numeric value,
    - speculate about intent, the customer, or anything outside the features.

The LLM receives ONLY the already-computed structured findings - never the raw
transaction, never the label, never the model. Its output is validated against
the source findings by `_validate_polish()` and DISCARDED, falling back to the
deterministic text, if it mentions any feature outside the top-K. The
explanation a customer or an auditor sees must be traceable to a number this
module actually computed. An LLM that is allowed to add reasons is an LLM that
is allowed to invent them.
================================================================================
"""
from __future__ import annotations

import re
from dataclasses import dataclass, asdict

import joblib
import numpy as np
import pandas as pd
import shap

from . import config

# --------------------------------------------------------------- glossary
# Technical feature name -> (plain-language name, higher-value-means).
# Anything not listed falls back to a generated description, so a schema with
# 339 V-columns still produces readable output.
FEATURE_GLOSSARY: dict[str, tuple[str, str]] = {
    "amt_inr": ("the transaction amount", "larger"),
    "amt_log": ("the transaction amount", "larger"),
    "TransactionAmt": ("the transaction amount", "larger"),
    "amt_decimal": ("the fractional part of the amount", "less round"),
    "amt_is_round": ("the amount being a round number", "round"),
    "amt_cents": ("the paise portion of the amount", "higher"),
    "hour_of_day": ("the hour of day", "later"),
    "hour_sin": ("the time of day", "shifted"),
    "hour_cos": ("the time of day", "shifted"),
    "day_of_week": ("the day of the week", "later in the week"),
    "p_email_disposable": ("the payer using a disposable email provider", "disposable"),
    "r_email_disposable": ("the recipient using a disposable email provider", "disposable"),
    "p_email_missing": ("a missing payer email domain", "missing"),
    "r_email_missing": ("a missing recipient email domain", "missing"),
    "email_domains_match": ("payer and recipient email domains matching", "matching"),
    "p_email_suffix_len": ("the payer email domain suffix", "longer"),
    "r_email_suffix_len": ("the recipient email domain suffix", "longer"),
    "n_missing": ("how many fields are missing on this transaction", "more missing"),
    "has_identity": ("whether device/identity data was available", "available"),
    "card1_freq": ("how often this card identifier has been seen before", "more often"),
    "card2_freq": ("how often this card BIN has been seen before", "more often"),
    "addr1_freq": ("how often this billing address has been seen before", "more often"),
    "P_emaildomain_freq": ("how common the payer email domain is", "more common"),
    "DeviceInfo_freq": ("how often this device fingerprint has been seen before", "more often"),
    "amt_to_card1_mean": ("the amount relative to this card's usual spend", "higher than usual"),
    "amt_to_addr1_mean": ("the amount relative to this address's usual spend", "higher than usual"),
    "card1": ("the card identifier", "higher"),
    "addr1": ("the billing address code", "higher"),
    "dist1": ("the distance between billing and transaction location", "further"),
    "dist2": ("the secondary distance measure", "further"),
    "ProductCD_enc": ("the product category", "different"),
    "card4_enc": ("the card network", "different"),
    "card6_enc": ("the card type (debit/credit)", "different"),
    "P_emaildomain_enc": ("the payer email domain", "different"),
    "R_emaildomain_enc": ("the recipient email domain", "different"),
    "DeviceType_enc": ("the device type", "different"),
    "DeviceInfo_enc": ("the device fingerprint", "different"),
}


def humanise(feature: str) -> str:
    """Plain-language name for any feature, including ones not in the glossary."""
    if feature in FEATURE_GLOSSARY:
        return FEATURE_GLOSSARY[feature][0]
    if re.fullmatch(r"C\d+", feature):
        return f"velocity counter {feature} (recent activity on this card/address)"
    if re.fullmatch(r"D\d+", feature):
        return f"time-delta feature {feature} (days since a prior event, i.e. account age)"
    if re.fullmatch(r"V\d+", feature):
        return f"anonymised risk feature {feature}"
    if re.fullmatch(r"M\d+_enc", feature):
        return f"identity match flag {feature[:-4]} (address/name verification)"
    if re.fullmatch(r"id_\d+(_enc)?", feature):
        return f"device/identity attribute {feature.replace('_enc', '')}"
    return feature.replace("_enc", "").replace("_", " ")


@dataclass
class Contribution:
    feature: str
    plain_name: str
    value: float
    shap_value: float          # log-odds contribution
    direction: str             # "raised" | "lowered"
    share_of_evidence: float   # |shap| as a share of total |shap| in the row

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Explanation:
    top_contributions: list[Contribution]
    summary: str
    base_log_odds: float
    output_log_odds: float
    generated_by: str          # provenance: which code path wrote `summary`

    def to_dict(self) -> dict:
        return {
            "top_contributions": [c.to_dict() for c in self.top_contributions],
            "summary": self.summary,
            "base_log_odds": self.base_log_odds,
            "output_log_odds": self.output_log_odds,
            "generated_by": self.generated_by,
        }


def _fmt_value(feature: str, value: float) -> str:
    if not np.isfinite(value):
        return "missing"
    if feature in ("amt_inr", "TransactionAmt"):
        return f"Rs {value:,.2f}"
    if feature.endswith("_freq"):
        return f"{value:.4%} of past traffic"
    if feature in ("hour_of_day",):
        return f"{int(value):02d}:00"
    if feature in ("p_email_disposable", "r_email_disposable", "amt_is_round",
                   "has_identity", "email_domains_match", "p_email_missing",
                   "r_email_missing"):
        return "yes" if value >= 0.5 else "no"
    if abs(value - round(value)) < 1e-6 and abs(value) < 1e6:
        return f"{int(round(value))}"
    return f"{value:,.2f}"


class Explainer:
    """TreeSHAP wrapper producing auditable per-transaction explanations."""

    def __init__(self, model, feature_names: list[str]) -> None:
        # tree_path_dependent: no background data needed, and it avoids the
        # categorical-split incompatibility the interventional mode can hit
        # with XGBoost. See module docstring.
        self.explainer = shap.TreeExplainer(
            model, feature_perturbation="tree_path_dependent")
        self.feature_names = list(feature_names)

    def shap_matrix(self, X: pd.DataFrame) -> tuple[np.ndarray, float]:
        vals = self.explainer.shap_values(X, check_additivity=False)
        if isinstance(vals, list):           # some versions return per-class lists
            vals = vals[-1]
        vals = np.asarray(vals)
        if vals.ndim == 3:                   # (n, features, classes)
            vals = vals[..., -1]
        base = self.explainer.expected_value
        base = float(np.ravel(base)[-1]) if np.ndim(base) else float(base)
        return vals, base

    def explain_row(
        self,
        x_row: pd.Series,
        shap_row: np.ndarray,
        base: float,
        top_k: int = config.SHAP_TOP_K,
        action: str = "",
        detector_score: float | None = None,
        threshold: float | None = None,
    ) -> Explanation:
        abs_vals = np.abs(shap_row)
        total = float(abs_vals.sum()) or 1.0
        order = np.argsort(-abs_vals)[:top_k]

        contribs = [
            Contribution(
                feature=self.feature_names[i],
                plain_name=humanise(self.feature_names[i]),
                value=float(x_row.iloc[i]),
                shap_value=float(shap_row[i]),
                direction="raised" if shap_row[i] > 0 else "lowered",
                share_of_evidence=float(abs_vals[i] / total),
            )
            for i in order
        ]
        net = float(shap_row.sum())
        return Explanation(
            top_contributions=contribs,
            summary=narrate(contribs, action, net_log_odds=net,
                            detector_score=detector_score, threshold=threshold),
            base_log_odds=base,
            output_log_odds=float(base + net),
            generated_by="deterministic_shap_narration",
        )

    def explain_frame(self, X: pd.DataFrame, actions=None, top_k=config.SHAP_TOP_K,
                      detector_scores=None, threshold=None):
        vals, base = self.shap_matrix(X)
        acts = list(actions) if actions is not None else [""] * len(X)
        scr = list(detector_scores) if detector_scores is not None else [None] * len(X)
        return [self.explain_row(X.iloc[i], vals[i], base, top_k, acts[i],
                                 detector_score=scr[i], threshold=threshold)
                for i in range(len(X))]


def narrate(contribs: list[Contribution], action: str = "",
            net_log_odds: float | None = None,
            detector_score: float | None = None,
            threshold: float | None = None) -> str:
    """
    Deterministic plain-language summary. NO model involved.

    Every clause below is generated from a value in `contribs`, which came
    directly from the SHAP computation. Nothing here can state a reason the
    SHAP output does not contain.

    `net_log_odds` is the sum of ALL SHAP values for the row, not just the
    top-K. It is needed because the top-K can genuinely point the opposite way
    to the overall score when the evidence is diffuse - the model adds up many
    small signals and no single one dominates. Saying "risk was reduced by X"
    and then "so this was blocked" without explaining that would be incoherent
    to a reviewer, so that case is called out explicitly below rather than
    papered over.
    """
    if not contribs:
        return "No individual feature contributed materially to this score."

    raised = [c for c in contribs if c.direction == "raised"]
    lowered = [c for c in contribs if c.direction == "lowered"]

    def phrase(c: Contribution) -> str:
        return (f"{c.plain_name} ({_fmt_value(c.feature, c.value)}), "
                f"accounting for {c.share_of_evidence:.0%} of the evidence")

    parts: list[str] = []
    if raised:
        parts.append("Risk was raised mainly by " +
                     _join([phrase(c) for c in raised]) + ".")
    if lowered:
        lead = "Risk was reduced by " if not raised else "Working against that, "
        if raised:
            parts.append(lead + _join([phrase(c) for c in lowered]) +
                         " pushed the score down.")
        else:
            parts.append(lead + _join([phrase(c) for c in lowered]) + ".")

    # --- diffuse-evidence and conflicting-top-K caveats -------------------
    top_share = sum(c.share_of_evidence for c in contribs)
    top_sum = sum(c.shap_value for c in contribs)
    if net_log_odds is not None:
        conflict = (top_sum > 0) != (net_log_odds > 0) and abs(net_log_odds) > 1e-6
        if conflict:
            heading = "upwards" if net_log_odds > 0 else "downwards"
            parts.append(
                f"Note: these are the largest individual factors, but the score "
                f"overall was pushed {heading} by the combined weight of many "
                f"smaller signals rather than by any one of them.")
    if top_share < 0.25:
        parts.append(
            f"No single factor dominated - the top three together account for "
            f"only {top_share:.0%} of the total evidence.")

    # The decision is made by comparing the SCORE to the THRESHOLD, not by
    # counting the top-K factors. Stating that keeps the explanation honest
    # when the largest named factors point the other way - the threshold is
    # deliberately low because a missed fraud costs far more than friction.
    band = ""
    if detector_score is not None and threshold is not None:
        rel = "at or above" if detector_score >= threshold else "below"
        band = (f" The detector scored this {detector_score:.3f}, {rel} the "
                f"cost-optimised threshold of {threshold:.3f}.")

    tail = {
        "AUTO_BLOCK": (" Both models agreed on high risk, so this was blocked "
                       "automatically."),
        "AUTO_ALLOW": (" Both models agreed on low risk, so this was allowed "
                       "automatically."),
        "ESCALATE_TO_REVIEW": (" The two models disagreed, so this was sent to a "
                               "human reviewer rather than actioned automatically."),
    }.get(action, "")

    return " ".join(parts) + band + tail


def _join(items: list[str]) -> str:
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return f"{items[0]} and {items[1]}"
    return ", ".join(items[:-1]) + f", and {items[-1]}"


# ---------------------------------------------------------------------------
# OPTIONAL LLM REPHRASING - DISABLED BY DEFAULT. See the constraint block in
# the module docstring. This function is deliberately inert unless a caller
# passes an explicit client, and its output is validated before use.
# ---------------------------------------------------------------------------
def _validate_polish(text: str, contribs: list[Contribution]) -> bool:
    """Reject rephrasings that mention anything outside the SHAP top-K.

    This is a guard, not a guarantee: it catches an LLM naming a feature that
    was not in the findings. It cannot catch every possible fabrication, which
    is exactly why the deterministic path is the default.
    """
    allowed = {c.plain_name.lower() for c in contribs}
    allowed |= {c.feature.lower() for c in contribs}
    lowered = text.lower()
    # Iterate items() directly. An earlier version lowercased the KEYS and then
    # looked them up, which raised KeyError on every capitalised feature name
    # ("TransactionAmt", "ProductCD_enc", ...). Because this guard is called
    # outside llm_polish's try/except, that turned the safety check into a
    # crash — the guard would have taken down the request it was meant to
    # protect. Caught by tests/test_audit_and_explain.py.
    for plain, _direction in FEATURE_GLOSSARY.values():
        p = plain.lower()
        if p in lowered and p not in allowed:
            return False
    return True


def llm_polish(explanation: Explanation, client=None, model: str = "claude-sonnet-5") -> Explanation:
    """
    Rephrase an ALREADY-COMPUTED explanation. Returns it unchanged if no client
    is supplied, which is the default everywhere in this repo.

    The prompt passes ONLY the structured SHAP findings. The LLM never sees the
    transaction, the label, or the model. If validation fails, the
    deterministic summary is kept.
    """
    if client is None:
        return explanation

    findings = "\n".join(
        f"- {c.plain_name}: value {_fmt_value(c.feature, c.value)}, "
        f"{c.direction} risk, {c.share_of_evidence:.0%} of the evidence"
        for c in explanation.top_contributions
    )
    prompt = (
        "Rewrite the following fraud-model findings as one clear sentence for a "
        "risk analyst.\n\n"
        "HARD RULES:\n"
        "- Use ONLY the factors listed. Do not add any other factor or reason.\n"
        "- Do not change any number or the raised/lowered direction.\n"
        "- Do not speculate about the customer, their intent, or anything else.\n"
        "- If you cannot comply, repeat the findings verbatim.\n\n"
        f"FINDINGS:\n{findings}"
    )
    try:
        resp = client.messages.create(
            model=model, max_tokens=250,
            messages=[{"role": "user", "content": prompt}],
        )
        text = resp.content[0].text.strip()
    except Exception:
        return explanation                     # never fail a decision on the LLM

    if not text or not _validate_polish(text, explanation.top_contributions):
        return explanation                     # fall back to deterministic text

    explanation.summary = text
    explanation.generated_by = f"llm_rephrase_of_shap({model})"
    return explanation


def main() -> None:
    """Smoke test: explanations for a few real test transactions of each type."""
    import json
    from .features import FeatureEngineer, load_raw, temporal_split

    print("=" * 74)
    print("STEP 5  EXPLAINER  |  TreeSHAP, tree_path_dependent")
    print("=" * 74)

    threshold = json.load(open(config.DETECTOR_REPORT_PATH))["threshold"]["deployed"]
    model = joblib.load(config.DETECTOR_PATH)
    fe: FeatureEngineer = joblib.load(config.FEATURES_PATH)
    df = load_raw()
    _, test_df, _ = temporal_split(df)
    X_test = fe.transform(test_df)

    scores = pd.read_csv(f"{config.MODELS_DIR}/test_scores.csv")
    ex = Explainer(model, list(X_test.columns))
    print(f"  explainer ready | base value (log-odds) = "
          f"{ex.shap_matrix(X_test.head(2))[1]:.4f}")

    for action in ("AUTO_BLOCK", "ESCALATE_TO_REVIEW", "AUTO_ALLOW"):
        idx = scores.index[scores["action"] == action][:2]
        print("\n" + "-" * 74)
        print(f"  {action}")
        print("-" * 74)
        for i in idx:
            row = scores.loc[i]
            e = ex.explain_frame(X_test.iloc[[i]], [action],
                                 detector_scores=[row.detector_score],
                                 threshold=threshold)[0]
            print(f"\n  TransactionID {int(row.TransactionID)} | "
                  f"Rs {row.amount_inr:,.2f} | actual label: "
                  f"{'FRAUD' if row.isFraud else 'legitimate'}")
            print(f"  detector {row.detector_score:.3f} | verifier {row.verifier_score:.3f}")
            for c in e.top_contributions:
                print(f"    {c.direction:>7} risk  {c.shap_value:+.3f}  "
                      f"({c.share_of_evidence:>4.0%})  {c.plain_name} "
                      f"= {_fmt_value(c.feature, c.value)}")
            print(f"  SUMMARY: {e.summary}")

    # Additivity check: base + sum(shap) must reconstruct the model margin.
    sample = X_test.head(200)
    vals, base = ex.shap_matrix(sample)
    margin = model.predict(sample, output_margin=True)
    err = float(np.max(np.abs(base + vals.sum(axis=1) - margin)))
    print("\n" + "-" * 74)
    print(f"  ADDITIVITY CHECK: max |base + sum(SHAP) - model margin| = {err:.2e}")
    print(f"  -> {'PASS' if err < 1e-3 else 'FAIL'} (explanations reconstruct the "
          f"actual model output, so they are faithful, not decorative)")
    if err >= 1e-3:
        raise SystemExit("SHAP additivity check failed.")


if __name__ == "__main__":
    main()
