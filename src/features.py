"""
Shared feature engineering for training AND serving.

The single most important property of this module: everything that "learns"
anything from the data (category vocabularies, frequency maps, per-card
amount statistics) is fitted on the TRAINING SLICE ONLY, then reused verbatim
at scoring time. Fitting an encoder on the full dataset before splitting is a
subtle form of leakage; doing it here, once, in one class, is what keeps the
training numbers and the live API numbers comparable.

The same code path serves:
  - batch training   (FeatureEngineer.fit / .transform on a DataFrame)
  - live inference   (.transform_one on a single dict from the API)

Column selection is by NAME, so the synthetic dataset (22 V-columns) and the
real IEEE-CIS dataset (339 V-columns) both work with no code change.
"""
from __future__ import annotations

import os
import re
from typing import Any

import numpy as np
import pandas as pd

from . import config

# ---------------------------------------------------------------------------
# Domain knowledge, not learned from the data: publicly-known disposable /
# throwaway email providers. Declared here rather than derived from the labels
# so it cannot leak test information.
# ---------------------------------------------------------------------------
DISPOSABLE_DOMAINS = {
    "mail.com", "protonmail.com", "gmx.de", "web.de", "yandex.ru", "mail.ru",
    "hushmail.com", "temp-mail.org", "guerrillamail.com", "10minutemail.com",
    "throwawaymail.com", "sharklasers.com", "getnada.com", "maildrop.cc",
    "outlook.de", "gmx.net", "aim.com", "netzero.net", "cfl.rr.com",
}

# Columns that are identifiers or targets, never fed to the model as-is.
EXCLUDE_ALWAYS = {"TransactionID", "isFraud", "TransactionDT"}

# Categorical columns in the IEEE-CIS schema (present in both datasets).
BASE_CATEGORICAL = [
    "ProductCD", "card4", "card6", "P_emaildomain", "R_emaildomain",
    "M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8", "M9",
    "DeviceType", "DeviceInfo",
]

# Columns we frequency-encode: high-cardinality identifiers where "how often
# has this value been seen before" is far more informative than the value.
FREQ_ENCODE_COLS = ["card1", "card2", "addr1", "P_emaildomain", "DeviceInfo"]

# Columns whose per-group mean amount we compare each transaction against.
AMOUNT_GROUP_COLS = ["card1", "addr1"]


def load_raw(data_dir: str | None = None) -> pd.DataFrame:
    """Left-join transaction and identity tables, exactly as Kaggle intends."""
    data_dir = data_dir or config.DATA_DIR
    tp = os.path.join(data_dir, config.TRANSACTION_FILE)
    ip = os.path.join(data_dir, config.IDENTITY_FILE)
    if not os.path.exists(tp):
        raise FileNotFoundError(
            f"No transaction file at {tp}. Run:  python data/generate_synthetic_data.py\n"
            f"or point config.DATA_DIR at the real IEEE-CIS download."
        )

    txn = pd.read_csv(tp)
    if os.path.exists(ip):
        ident = pd.read_csv(ip)
        # The real Kaggle test_identity.csv uses "id-01" style names in some
        # releases; normalise to the "id_01" form used by train_identity.csv.
        ident.columns = [c.replace("-", "_") for c in ident.columns]
        df = txn.merge(ident, on="TransactionID", how="left")
        # concat rather than assignment: inserting a column into the freshly
        # merged 435-column frame triggers a pandas fragmentation copy.
        has_id = df["TransactionID"].isin(ident["TransactionID"]).astype(np.int8)
        df = pd.concat([df, has_id.rename("_has_identity")], axis=1)
    else:
        df = txn
        df["_has_identity"] = np.int8(0)

    # Timestamp order is a hard requirement for the temporal split.
    df = df.sort_values("TransactionDT", kind="mergesort").reset_index(drop=True)
    return df


def temporal_split(df: pd.DataFrame, train_fraction: float | None = None):
    """
    TEMPORAL split: earliest `train_fraction` of transactions by TransactionDT
    become train, the latest remainder becomes test.

    THIS IS DELIBERATELY NOT A RANDOM SPLIT. A random split lets the model see
    transactions that occurred AFTER the ones it is evaluated on, which leaks
    future information (fraud rings, compromised card ranges and device
    fingerprints all persist across neighbouring transactions). It is the most
    common way fraud benchmarks inflate their own reported performance.
    See EVALUATION_METHODOLOGY.md for the measured size of that effect.
    """
    train_fraction = train_fraction or config.TRAIN_FRACTION
    df = df.sort_values("TransactionDT", kind="mergesort").reset_index(drop=True)
    cut = int(len(df) * train_fraction)
    split_dt = int(df["TransactionDT"].iloc[cut])
    train = df.iloc[:cut].reset_index(drop=True)
    test = df.iloc[cut:].reset_index(drop=True)
    return train, test, split_dt


def _email_suffix(domain: Any) -> str:
    if not isinstance(domain, str) or not domain:
        return "__missing__"
    parts = domain.split(".")
    return parts[-1] if len(parts) > 1 else "__other__"


class FeatureEngineer:
    """Fit-on-train / transform-anywhere feature builder."""

    def __init__(self) -> None:
        self.categorical_cols: list[str] = []
        self.numeric_cols: list[str] = []
        self.feature_names: list[str] = []
        self.category_maps: dict[str, dict[Any, int]] = {}
        self.freq_maps: dict[str, dict[Any, float]] = {}
        self.group_amount_means: dict[str, dict[Any, float]] = {}
        self.global_amount_mean: float = 0.0
        self.medians: dict[str, float] = {}
        self.fitted: bool = False

    # ------------------------------------------------------------- internals
    def _discover_columns(self, df: pd.DataFrame) -> None:
        """Pick columns by name/dtype so 22-V and 339-V schemas both work."""
        cats, nums = [], []
        for col in df.columns:
            if col in EXCLUDE_ALWAYS or col.startswith("_"):
                continue
            if col in BASE_CATEGORICAL:
                cats.append(col)
            elif re.fullmatch(r"id_\d{2}", col) and not pd.api.types.is_numeric_dtype(df[col]):
                cats.append(col)              # id_12..id_38 are categorical
            elif pd.api.types.is_numeric_dtype(df[col]):
                nums.append(col)
            else:
                cats.append(col)              # any other object column
        self.categorical_cols = cats
        self.numeric_cols = nums

    def _derive(self, df: pd.DataFrame) -> pd.DataFrame:
        """Derived features. Pure row-wise or fitted-map lookups only."""
        out = pd.DataFrame(index=df.index)

        amt = pd.to_numeric(df.get("TransactionAmt"), errors="coerce").astype(float)
        amt_inr = amt * config.AMOUNT_TO_INR
        out["amt_inr"] = amt_inr
        out["amt_log"] = np.log1p(amt_inr.clip(lower=0))
        # Round-number amounts behave differently from organic ones.
        decimals = amt_inr - np.floor(amt_inr)
        out["amt_decimal"] = decimals
        out["amt_is_round"] = (decimals < 1e-9).astype(np.int8)
        out["amt_cents"] = np.round(decimals * 100).astype("float32")

        # Time-of-day / day-of-week from the seconds-offset timestamp.
        dt = pd.to_numeric(df.get("TransactionDT"), errors="coerce").astype(float)
        out["hour_of_day"] = (dt / 3600.0) % 24
        out["day_of_week"] = (dt / 86400.0) % 7
        # Cyclical encodings so 23:00 and 01:00 are near each other.
        out["hour_sin"] = np.sin(2 * np.pi * out["hour_of_day"] / 24)
        out["hour_cos"] = np.cos(2 * np.pi * out["hour_of_day"] / 24)

        # Email-domain signals.
        for col, tag in (("P_emaildomain", "p"), ("R_emaildomain", "r")):
            series = df[col] if col in df.columns else pd.Series(
                [None] * len(df), index=df.index, dtype=object)
            series = series.where(series.notna(), None)
            out[f"{tag}_email_disposable"] = series.map(
                lambda d: 1 if isinstance(d, str) and d.lower() in DISPOSABLE_DOMAINS else 0
            ).astype(np.int8)
            out[f"{tag}_email_missing"] = series.isna().astype(np.int8)
            out[f"{tag}_email_suffix_len"] = series.map(
                lambda d: len(_email_suffix(d))).astype("float32")

        if "P_emaildomain" in df.columns and "R_emaildomain" in df.columns:
            p, r = df["P_emaildomain"], df["R_emaildomain"]
            out["email_domains_match"] = (
                p.notna() & r.notna() & (p.astype(str) == r.astype(str))
            ).astype(np.int8)
        else:
            out["email_domains_match"] = np.int8(0)

        # Row-level missingness is itself predictive (thin / new identities).
        #
        # Counted over the FITTED column list, reindexed — not over whatever
        # columns this particular frame happens to carry. A real API payload
        # omits absent fields rather than sending them as null, so counting
        # `df.columns` scored n_missing = 0 for a sparse transaction that the
        # batch path scored at 229. That is a train/serve skew, and it is
        # exactly the bug this shared module exists to prevent.
        fitted_cols = self.numeric_cols + self.categorical_cols
        if fitted_cols:
            present = df.reindex(columns=fitted_cols)
        else:                                   # during fit(), before discovery
            present = df[[c for c in df.columns
                          if c not in EXCLUDE_ALWAYS and not c.startswith("_")]]
        out["n_missing"] = present.isna().sum(axis=1).astype("float32")
        out["has_identity"] = (
            df["_has_identity"] if "_has_identity" in df.columns else 0
        )

        # Frequency encodings (maps fitted on train; unseen value -> 0).
        for col in FREQ_ENCODE_COLS:
            fmap = self.freq_maps.get(col, {})
            if col in df.columns:
                out[f"{col}_freq"] = df[col].map(fmap).fillna(0.0).astype("float32")
            else:
                out[f"{col}_freq"] = np.float32(0.0)

        # Amount vs. the typical amount seen for this card / address in train.
        for col in AMOUNT_GROUP_COLS:
            gmap = self.group_amount_means.get(col, {})
            if col in df.columns:
                grp_mean = df[col].map(gmap).astype(float)
            else:
                grp_mean = pd.Series(np.nan, index=df.index, dtype=float)
            grp_mean = grp_mean.fillna(self.global_amount_mean)
            denom = grp_mean.replace(0, np.nan)
            out[f"amt_to_{col}_mean"] = (amt_inr / denom).astype("float32")

        return out

    # ------------------------------------------------------------------ API
    def fit(self, train_df: pd.DataFrame) -> "FeatureEngineer":
        """Learn vocabularies and maps from the TRAINING SLICE ONLY."""
        self._discover_columns(train_df)

        # Ordinal category vocabularies. Unseen / missing at transform time
        # map to -1, which XGBoost handles as its own branch.
        for col in self.categorical_cols:
            vals = train_df[col].dropna().astype(str).unique()
            self.category_maps[col] = {v: i for i, v in enumerate(sorted(vals))}

        n = len(train_df)
        for col in FREQ_ENCODE_COLS:
            if col in train_df.columns:
                self.freq_maps[col] = (train_df[col].value_counts() / n).to_dict()

        amt_inr = pd.to_numeric(train_df["TransactionAmt"], errors="coerce") * config.AMOUNT_TO_INR
        self.global_amount_mean = float(amt_inr.mean())
        for col in AMOUNT_GROUP_COLS:
            if col in train_df.columns:
                self.group_amount_means[col] = (
                    amt_inr.groupby(train_df[col]).mean().to_dict()
                )

        self.fitted = True

        # Establish the final feature ordering by transforming a small sample.
        sample = self.transform(train_df.head(min(200, len(train_df))))
        self.feature_names = list(sample.columns)

        # Medians for imputing a missing numeric at serving time. XGBoost
        # handles NaN natively, so these are only used by the verifier, which
        # (being a scikit-learn model) cannot accept NaN.
        full = self.transform(train_df)
        self.medians = full.median(numeric_only=True).fillna(0.0).to_dict()
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self.fitted:
            raise RuntimeError("FeatureEngineer.fit() must be called before transform().")

        parts: list[pd.DataFrame] = []

        # Numeric passthrough (XGBoost consumes NaN directly).
        #
        # Built column-by-column straight into float32 arrays rather than
        # `df[cols].apply(pd.to_numeric).astype("float32")`. That one-liner
        # consolidates every numeric column into a single float64 block before
        # downcasting: on the real IEEE-CIS schema that is 399 columns x 413k
        # rows = 1.23 GiB allocated and immediately thrown away, which is
        # exactly where this OOM'd on the full dataset.
        n = len(df)
        num_data: dict[str, np.ndarray] = {}
        for c in self.numeric_cols:
            if c in df.columns:
                num_data[c] = pd.to_numeric(df[c], errors="coerce").to_numpy(
                    dtype="float32", na_value=np.float32("nan"))
            else:
                num_data[c] = np.full(n, np.nan, dtype="float32")
        parts.append(pd.DataFrame(num_data, index=df.index, columns=self.numeric_cols))

        # Ordinal-encoded categoricals.
        cat = pd.DataFrame(index=df.index)
        for col in self.categorical_cols:
            cmap = self.category_maps.get(col, {})
            if col in df.columns:
                cat[f"{col}_enc"] = (
                    df[col].astype("object").where(df[col].notna(), None)
                    .map(lambda v: cmap.get(str(v), -1) if v is not None else -1)
                    .astype("float32")
                )
            else:
                cat[f"{col}_enc"] = np.float32(-1)
        parts.append(cat)

        parts.append(self._derive(df).astype("float32"))

        out = pd.concat(parts, axis=1)
        if self.feature_names:          # enforce stable column order
            for c in self.feature_names:
                if c not in out.columns:
                    out[c] = np.float32(np.nan)
            out = out[self.feature_names]
        return out.astype("float32")

    def transform_one(self, record: dict[str, Any]) -> pd.DataFrame:
        """Serving path: a single transaction dict -> one feature row.

        Uses the exact same code as batch training, so there is no
        train/serve skew by construction.
        """
        row = dict(record)
        row.setdefault("TransactionID", -1)
        row.setdefault("TransactionDT", 0)
        row.setdefault("TransactionAmt", 0.0)
        row.setdefault("_has_identity", int(
            any(k.startswith("id_") or k in ("DeviceType", "DeviceInfo") for k in record)
        ))
        return self.transform(pd.DataFrame([row]))

    def fill_for_sklearn(self, X: pd.DataFrame) -> pd.DataFrame:
        """NaN-free copy for scikit-learn models (the Isolation Forest)."""
        filled = X.copy()
        med = pd.Series(self.medians, dtype="float64").reindex(filled.columns)
        filled = filled.fillna(med.to_dict())
        return filled.fillna(0.0).replace([np.inf, -np.inf], 0.0).astype("float32")
