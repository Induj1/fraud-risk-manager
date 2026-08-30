"""
Central configuration for the Fraud Risk Manager.

SWAPPING SYNTHETIC -> REAL IEEE-CIS DATA IS A ONE-LINE CHANGE:
set DATA_DIR to the folder holding the real train_transaction.csv and
train_identity.csv (and set AMOUNT_TO_INR, since IEEE-CIS amounts are USD).
Nothing else in the codebase needs to change - column names are
Kaggle-compatible throughout and the feature layer selects columns by name.
"""
from __future__ import annotations

import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# --------------------------------------------------------------------- data
# >>> THE ONE LINE TO CHANGE <<<
# Synthetic:  os.path.join(ROOT, "data", "synthetic")
# Real Kaggle IEEE-CIS: os.path.join(ROOT, "data", "ieee")
TRANSACTION_FILE = "train_transaction.csv"
IDENTITY_FILE = "train_identity.csv"

SYNTHETIC_DIR = os.path.join(ROOT, "data", "synthetic")
IEEE_DIR = os.path.join(ROOT, "data", "ieee")


def _default_data_dir() -> str:
    """
    Prefer the real IEEE-CIS data when it has been downloaded, else fall back
    to the synthetic generator.

    This is what makes the repo work on a clean clone (no Kaggle account
    needed) while automatically using the real thing once it is present.
    Every report records which dataset produced it, so the numbers are never
    ambiguous about their source.
    """
    real = os.path.join(IEEE_DIR, TRANSACTION_FILE)
    return IEEE_DIR if os.path.exists(real) else SYNTHETIC_DIR


DATA_DIR = os.environ.get("FRM_DATA_DIR") or _default_data_dir()

# The synthetic generator emits INR directly, so 1.0. The real IEEE-CIS
# TransactionAmt is USD, so it is converted to keep the rupee cost model
# meaningful. Override with FRM_AMOUNT_TO_INR.
_DEFAULT_RATE = 85.0 if DATA_DIR == IEEE_DIR else 1.0
AMOUNT_TO_INR = float(os.environ.get("FRM_AMOUNT_TO_INR", _DEFAULT_RATE))

# Human-readable label for reports and the dashboard.
DATASET_NAME = "IEEE-CIS (real)" if DATA_DIR == IEEE_DIR else "synthetic"

MODELS_DIR = os.path.join(ROOT, "models")
OUTPUTS_DIR = os.path.join(ROOT, "outputs")
AUDIT_LOG_PATH = os.path.join(OUTPUTS_DIR, "audit_log.jsonl")

# ------------------------------------------------------------------- split
# TEMPORAL split, never random. See EVALUATION_METHODOLOGY.md.
TRAIN_FRACTION = 0.70          # earliest 70% by TransactionDT -> train
RANDOM_SEED = 42

# --------------------------------------------------------------- cost model
# A false negative costs the FULL transaction amount (the money is gone).
# A false positive costs a flat customer-friction charge: a declined good
# customer means support contact, retry, and some churn risk.
FALSE_POSITIVE_COST_INR = float(os.environ.get("FRM_FP_COST", "150.0"))

# An escalation is not free either: a human analyst reviews it. This is only
# used for reporting the operational cost of the escalation band; the
# threshold sweep itself is run on the detector alone (see train_detector.py).
MANUAL_REVIEW_COST_INR = float(os.environ.get("FRM_REVIEW_COST", "40.0"))

# ------------------------------------------------- operational capacity limit
# Unconstrained cost minimisation is operationally naive. Because a false
# negative costs the full transaction amount and a false positive costs a flat
# fee, the pure optimum on real IEEE-CIS data flags ~53% of all traffic - which
# no review team on earth can staff, and which would make the product unusable.
#
# So the deployed threshold minimises cost SUBJECT TO a review-capacity budget:
# at most this share of traffic may be flagged. This is how fraud operations
# actually run - queue capacity is a hard constraint, not a preference.
#
# Both thresholds are reported: the unconstrained optimum is the theoretical
# cost floor, and the difference between them is the honest price of running a
# system a human team can actually operate.
MAX_FLAG_RATE = float(os.environ.get("FRM_MAX_FLAG_RATE", "0.15"))

# Naive baseline to beat: block every transaction above this amount quantile.
BASELINE_AMOUNT_QUANTILE = 0.95

# ------------------------------------------------- verifier / agreement gate
# The Isolation Forest is trained WITHOUT labels. Its contamination parameter
# is set near the expected anomaly rate, not the fraud rate - anomalous and
# fraudulent are different things, which is exactly why it is an independent
# second opinion rather than a second fraud model.
ISOLATION_FOREST_CONTAMINATION = 0.05
ISOLATION_FOREST_ESTIMATORS = 200
ISOLATION_FOREST_MAX_SAMPLES = 256

# The verifier's "high risk" cut is the anomaly-score quantile (on TRAIN) above
# which a transaction is considered anomalous. Calibrated in verifier.py.
VERIFIER_ANOMALY_QUANTILE = 0.95

# ------------------------------------------------------------ explainability
SHAP_TOP_K = 3                 # top-K contributing features per explanation
SHAP_BACKGROUND_SAMPLE = 500   # rows used to seed the TreeExplainer

# -------------------------------------------------------------- model files
DETECTOR_PATH = os.path.join(MODELS_DIR, "detector_xgb.joblib")
VERIFIER_PATH = os.path.join(MODELS_DIR, "verifier_iforest.joblib")
FEATURES_PATH = os.path.join(MODELS_DIR, "feature_engineer.joblib")
DETECTOR_REPORT_PATH = os.path.join(MODELS_DIR, "detector_report.json")
VERIFIER_REPORT_PATH = os.path.join(MODELS_DIR, "verifier_report.json")


def ensure_dirs() -> None:
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(OUTPUTS_DIR, exist_ok=True)
