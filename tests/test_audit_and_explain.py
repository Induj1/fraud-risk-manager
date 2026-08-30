"""
Audit-log integrity and explanation honesty.

The audit tests deliberately try to break the chain: an audit log that cannot
detect tampering is decoration. The explanation tests pin the constraint that
the narrator may only describe SHAP values it was actually given.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

from src.explain import Contribution, _validate_polish, humanise, llm_polish, narrate
from src.pipeline import AuditLog


# ------------------------------------------------------------------ audit log

@pytest.fixture()
def log(tmp_path):
    return AuditLog(str(tmp_path / "audit.jsonl"))


def _rec(seq: int, action: str = "AUTO_ALLOW") -> dict:
    return {"sequence": seq, "transaction_id": 1000 + seq, "action": action,
            "amount_inr": 100.0 * seq}


def test_first_record_chains_from_genesis(log):
    r = log.append(_rec(1))
    assert r["prev_hash"] == "GENESIS"
    assert len(r["record_hash"]) == 64          # sha256 hex


def test_each_record_chains_to_the_previous(log):
    a = log.append(_rec(1))
    b = log.append(_rec(2))
    assert b["prev_hash"] == a["record_hash"]


def test_chain_verifies_when_untouched(log):
    for i in range(1, 25):
        log.append(_rec(i))
    result = log.verify_chain()
    assert result["valid"] is True
    assert result["records"] == 24
    assert result["first_broken_index"] is None


def test_tampering_with_a_field_is_detected(log):
    """Edit an amount in the middle of the log; verification must fail there."""
    for i in range(1, 11):
        log.append(_rec(i))

    lines = open(log.path, encoding="utf-8").read().splitlines()
    victim = json.loads(lines[4])
    victim["amount_inr"] = 999_999.0            # the classic quiet edit
    lines[4] = json.dumps(victim, separators=(",", ":"))
    open(log.path, "w", encoding="utf-8").write("\n".join(lines) + "\n")

    result = log.verify_chain()
    assert result["valid"] is False
    assert result["first_broken_index"] == 4


def test_deleting_a_record_is_detected(log):
    for i in range(1, 11):
        log.append(_rec(i))
    lines = open(log.path, encoding="utf-8").read().splitlines()
    del lines[3]
    open(log.path, "w", encoding="utf-8").write("\n".join(lines) + "\n")

    assert log.verify_chain()["valid"] is False


def test_reordering_records_is_detected(log):
    for i in range(1, 11):
        log.append(_rec(i))
    lines = open(log.path, encoding="utf-8").read().splitlines()
    lines[2], lines[6] = lines[6], lines[2]
    open(log.path, "w", encoding="utf-8").write("\n".join(lines) + "\n")

    assert log.verify_chain()["valid"] is False


def test_appending_a_forged_record_is_detected(log):
    """An attacker who appends without recomputing the chain is caught."""
    log.append(_rec(1))
    forged = {**_rec(2), "prev_hash": "0" * 64, "record_hash": "f" * 64}
    with open(log.path, "a", encoding="utf-8") as f:
        f.write(json.dumps(forged, separators=(",", ":")) + "\n")

    assert log.verify_chain()["valid"] is False


def test_max_sequence_resumes_correctly(log):
    """Regression: _seq must come from max(sequence), never the record count."""
    assert log.max_sequence() == 0
    for i in (1, 2, 3):
        log.append(_rec(i))
    assert log.max_sequence() == 3

    # A filtered/truncated log where count != max must still resume safely.
    lines = open(log.path, encoding="utf-8").read().splitlines()
    open(log.path, "w", encoding="utf-8").write(lines[-1] + "\n")
    assert log.max_sequence() == 3, "count is 1 here; resuming from it would collide"


def test_reads_survive_a_corrupt_line(log):
    log.append(_rec(1))
    with open(log.path, "a", encoding="utf-8") as f:
        f.write("{not json at all\n")
    log.append(_rec(2))
    assert len(log.read()) == 2          # the bad line is skipped, not fatal


def test_empty_log_reads_as_empty(tmp_path):
    assert AuditLog(str(tmp_path / "nope.jsonl")).read() == []


# ----------------------------------------------------------------- explanations

def _c(name: str, shap: float, share: float = 0.1, value: float = 1.0) -> Contribution:
    return Contribution(
        feature=name, plain_name=humanise(name), value=value, shap_value=shap,
        direction="raised" if shap > 0 else "lowered", share_of_evidence=share,
    )


def test_narration_names_only_the_supplied_features():
    contribs = [_c("C1", 0.5), _c("D1", -0.3)]
    text = narrate(contribs, "AUTO_BLOCK", net_log_odds=0.2)
    assert "velocity counter C1" in text
    assert "time-delta feature D1" in text
    # A feature that was never passed in must not appear.
    assert "disposable" not in text.lower()


def test_narration_is_deterministic():
    contribs = [_c("C1", 0.5), _c("D1", -0.3)]
    a = narrate(contribs, "AUTO_BLOCK", net_log_odds=0.2)
    b = narrate(contribs, "AUTO_BLOCK", net_log_odds=0.2)
    assert a == b


def test_narration_flags_diffuse_evidence():
    """Top-3 covering little of the total must be stated, not hidden."""
    contribs = [_c("C1", 0.5, share=0.05), _c("D1", 0.4, share=0.04), _c("V12", 0.3, share=0.03)]
    text = narrate(contribs, "AUTO_BLOCK", net_log_odds=1.0)
    assert "No single factor dominated" in text


def test_narration_flags_top_k_conflicting_with_the_net_score():
    """Top factors pointing down while the score went up must be called out."""
    contribs = [_c("C1", -0.5), _c("D1", -0.4)]
    text = narrate(contribs, "AUTO_BLOCK", net_log_odds=+2.0)
    assert "smaller signals" in text


def test_narration_reports_score_against_threshold():
    text = narrate([_c("C1", 0.5)], "AUTO_BLOCK", net_log_odds=1.0,
                   detector_score=0.42, threshold=0.17)
    assert "0.420" in text and "0.170" in text


def test_narration_explains_each_action_type():
    for action, phrase in [
        ("AUTO_BLOCK", "blocked"),
        ("AUTO_ALLOW", "allowed"),
        ("ESCALATE_TO_REVIEW", "human reviewer"),
    ]:
        assert phrase in narrate([_c("C1", 0.5)], action, net_log_odds=1.0)


def test_narration_handles_no_contributions():
    assert "No individual feature" in narrate([], "AUTO_ALLOW")


# ------------------------------------------- the LLM may only rephrase, never add

def test_llm_hook_is_inert_without_a_client():
    """Default path must never call a model."""
    from src.explain import Explanation

    e = Explanation([_c("C1", 0.5)], "original text", 0.0, 1.0, "deterministic_shap_narration")
    out = llm_polish(e, client=None)
    assert out.summary == "original text"
    assert out.generated_by == "deterministic_shap_narration"


def test_polish_validator_rejects_an_invented_feature():
    """A rephrasing that introduces a factor not in the SHAP top-K is refused."""
    contribs = [_c("C1", 0.5)]
    bad = "Risk rose because the payer using a disposable email provider was detected."
    assert _validate_polish(bad, contribs) is False


def test_polish_validator_accepts_a_faithful_rephrasing():
    contribs = [_c("C1", 0.5)]
    good = "Risk rose mainly due to velocity counter C1 (recent activity on this card/address)."
    assert _validate_polish(good, contribs) is True


def test_llm_failure_falls_back_to_deterministic_text():
    """A raising client must never break a decision."""
    from src.explain import Explanation

    class Boom:
        class messages:
            @staticmethod
            def create(**kwargs):
                raise RuntimeError("provider down")

    e = Explanation([_c("C1", 0.5)], "deterministic", 0.0, 1.0, "deterministic_shap_narration")
    assert llm_polish(e, client=Boom()).summary == "deterministic"


def test_llm_output_naming_an_outside_feature_is_discarded():
    from src.explain import Explanation

    class Liar:
        class messages:
            @staticmethod
            def create(**kwargs):
                class R:
                    content = [type("T", (), {"text": "Blocked due to the transaction amount."})()]
                return R()

    e = Explanation([_c("C1", 0.5)], "deterministic", 0.0, 1.0, "deterministic_shap_narration")
    out = llm_polish(e, client=Liar())
    assert out.summary == "deterministic", "fabricated reason must be rejected"


@pytest.mark.parametrize(
    "feature,expected_fragment",
    [
        ("C3", "velocity counter"),
        ("D5", "time-delta"),
        ("V12", "anonymised risk feature"),
        ("M4_enc", "identity match flag"),
        ("amt_inr", "transaction amount"),
        ("p_email_disposable", "disposable email"),
    ],
)
def test_humanise_covers_every_feature_family(feature, expected_fragment):
    assert expected_fragment in humanise(feature)
