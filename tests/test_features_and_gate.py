"""
Split discipline, feature-layer leakage, and the agreement gate.

The tests that matter most here are the negative ones: that the temporal split
cannot overlap, that the encoder never learns anything from the test slice, and
that a model disagreement can never produce an autonomous action.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from data.generate_synthetic_data import generate
from src.features import FeatureEngineer, temporal_split
from src.verifier import AUTO_ALLOW, AUTO_BLOCK, ESCALATE, Verifier


@pytest.fixture(scope="module")
def raw() -> pd.DataFrame:
    """A small but realistically-shaped dataset. Fast enough to run in CI."""
    txn, ident = generate(n_rows=4000, seed=7)
    df = txn.merge(ident, on="TransactionID", how="left")
    df["_has_identity"] = df["TransactionID"].isin(ident["TransactionID"]).astype(np.int8)
    return df.sort_values("TransactionDT").reset_index(drop=True)


# ------------------------------------------------------------ temporal split

def test_split_is_temporal_not_random(raw):
    """Every training transaction must precede every test transaction."""
    train, test, split_dt = temporal_split(raw, 0.7)
    assert train["TransactionDT"].max() <= split_dt <= test["TransactionDT"].min()
    assert len(train) + len(test) == len(raw)


def test_split_shares_no_transaction_ids(raw):
    train, test, _ = temporal_split(raw, 0.7)
    assert set(train["TransactionID"]) & set(test["TransactionID"]) == set()


def test_split_proportion_is_respected(raw):
    train, test, _ = temporal_split(raw, 0.7)
    assert len(train) == pytest.approx(0.7 * len(raw), abs=1)


def test_split_is_deterministic(raw):
    a = temporal_split(raw, 0.7)[2]
    b = temporal_split(raw.sample(frac=1, random_state=3), 0.7)[2]
    assert a == b, "split point must not depend on incoming row order"


# ------------------------------------------------------- encoder is train-only

def test_encoder_vocabulary_is_learned_from_train_only(raw):
    """
    A category that appears ONLY in test must encode as -1 (unseen).

    If it encoded to a real code, the encoder had seen the test slice — the
    subtle leak this whole module exists to prevent.
    """
    train, test, _ = temporal_split(raw, 0.7)
    fe = FeatureEngineer().fit(train)

    probe = test.head(1).copy()
    probe["P_emaildomain"] = "definitely-not-in-train.example"
    encoded = fe.transform(probe)["P_emaildomain_enc"].iloc[0]
    assert encoded == -1


def test_frequency_maps_are_learned_from_train_only(raw):
    train, test, _ = temporal_split(raw, 0.7)
    fe = FeatureEngineer().fit(train)

    probe = test.head(1).copy()
    probe["card1"] = 999_999          # a card id that cannot be in train
    assert fe.transform(probe)["card1_freq"].iloc[0] == 0.0


def test_transform_is_stable_in_column_order(raw):
    train, test, _ = temporal_split(raw, 0.7)
    fe = FeatureEngineer().fit(train)
    assert list(fe.transform(train).columns) == list(fe.transform(test).columns)


def test_serving_path_matches_batch_path_exactly(raw):
    """transform_one() and transform() must agree, or training/serving skew."""
    train, test, _ = temporal_split(raw, 0.7)
    fe = FeatureEngineer().fit(train)

    batch = fe.transform(test)
    for i in (0, 5, 17):
        one = fe.transform_one(test.iloc[i].to_dict())
        delta = np.abs(one.to_numpy() - batch.iloc[[i]].to_numpy())
        assert np.nansum(delta > 1e-5) == 0


def test_serving_matches_batch_when_the_payload_omits_null_fields(raw):
    """
    Regression: a real API payload OMITS absent fields rather than sending
    them as null. Counting missingness over `df.columns` therefore scored
    n_missing = 0 for a sparse transaction that the batch path scored at 229 —
    a genuine train/serve skew that the earlier parity test missed, because it
    round-tripped a dict that still carried the NaN keys.
    """
    train, test, _ = temporal_split(raw, 0.7)
    fe = FeatureEngineer().fit(train)
    batch = fe.transform(test)

    for i in (0, 11, 42):
        row = test.iloc[i]
        # exactly what FastAPI delivers: nulls dropped by exclude_none
        payload = {k: v for k, v in row.to_dict().items()
                   if pd.notna(v) and k != "isFraud"}
        one = fe.transform_one(payload)

        assert one["n_missing"].iloc[0] == batch["n_missing"].iloc[i], (
            "missingness must be counted over the fitted column list, not over "
            "whatever columns this payload happened to include"
        )
        delta = np.abs(one.to_numpy() - batch.iloc[[i]].to_numpy())
        assert np.nansum(delta > 1e-4) == 0


def test_missing_columns_do_not_crash_serving(raw):
    """A sparse API payload is normal; the model handles NaN natively."""
    train, _, _ = temporal_split(raw, 0.7)
    fe = FeatureEngineer().fit(train)
    out = fe.transform_one({"TransactionAmt": 1234.5})
    assert out.shape == (1, len(fe.feature_names))


def test_sklearn_fill_removes_all_nan_and_inf(raw):
    train, test, _ = temporal_split(raw, 0.7)
    fe = FeatureEngineer().fit(train)
    filled = fe.fill_for_sklearn(fe.transform(test))
    assert not filled.isna().any().any()
    assert np.isfinite(filled.to_numpy()).all()


# --------------------------------------------------------- the agreement gate

def _gate(detector_high: bool, anomalous: bool) -> str:
    """Drive the real decision logic with a stubbed verifier."""
    v = Verifier(detector_threshold=0.5)
    v.is_anomalous = lambda X: np.array([anomalous])          # type: ignore[method-assign]
    v.anomaly_score = lambda X: np.array([0.9 if anomalous else 0.1])  # type: ignore[method-assign]
    score = np.array([0.9 if detector_high else 0.1])
    return v.decide(score, pd.DataFrame({"x": [0.0]}))[0].action


def test_both_high_risk_auto_blocks():
    assert _gate(detector_high=True, anomalous=True) == AUTO_BLOCK


def test_both_low_risk_auto_allows():
    assert _gate(detector_high=False, anomalous=False) == AUTO_ALLOW


def test_detector_high_verifier_calm_escalates():
    """Never auto-block on the detector's word alone."""
    assert _gate(detector_high=True, anomalous=False) == ESCALATE


def test_verifier_anomalous_detector_calm_escalates():
    """Never auto-allow on the detector's word alone."""
    assert _gate(detector_high=False, anomalous=True) == ESCALATE


@pytest.mark.parametrize(
    "detector_high,anomalous",
    [(True, False), (False, True)],
)
def test_disagreement_is_never_an_autonomous_action(detector_high, anomalous):
    """The core safety property of the whole system."""
    action = _gate(detector_high, anomalous)
    assert action not in (AUTO_BLOCK, AUTO_ALLOW)
    assert action == ESCALATE


def test_decision_carries_both_scores_and_agreement_flag():
    v = Verifier(detector_threshold=0.5)
    v.is_anomalous = lambda X: np.array([False])              # type: ignore[method-assign]
    v.anomaly_score = lambda X: np.array([0.2])               # type: ignore[method-assign]
    d = v.decide(np.array([0.8]), pd.DataFrame({"x": [0.0]}))[0]

    assert d.detector_score == pytest.approx(0.8)
    assert d.verifier_score == pytest.approx(0.2)
    assert d.detector_high is True
    assert d.verifier_anomalous is False
    assert d.agreement is False
    assert "DISAGREEMENT" in d.reason


def test_verifier_trains_without_labels(raw):
    """
    The verifier's fit signature takes no y. This is enforced structurally so
    nobody can quietly start passing labels into the 'independent' model.
    """
    import inspect

    params = inspect.signature(Verifier.fit).parameters
    assert "y" not in params and "labels" not in params
    assert list(params) == ["self", "X_train_filled"]
