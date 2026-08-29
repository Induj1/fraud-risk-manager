"""
Synthetic IEEE-CIS-shaped transaction data generator.

Purpose: let the ENTIRE pipeline (detector -> verifier -> explainer -> API ->
dashboard) be built, run and demoed with zero external dependencies, before
anyone downloads the real Kaggle data.

Column names are deliberately Kaggle-compatible (train_transaction.csv +
train_identity.csv schema) so that swapping to the real IEEE-CIS dataset is a
single path change in src/config.py, nothing else.

Fraud is deliberately correlated with a small number of features so the model
has genuine signal to learn:
  - higher transaction amounts (but with heavy overlap with the legit tail)
  - disposable / throwaway email domains
  - a SMALL SHARED POOL of card / device / address identifiers, simulating
    coordinated fraud rings reusing stolen instruments
  - elevated velocity counters (C1..C14) and short account age (D1..D15)

Deliberate realism constraints:
  - class imbalance ~3.5% fraud
  - label noise: some fraud looks perfectly normal, some legit looks terrible
  - 18% of fraud is low-value "card testing", which defeats any pure
    amount-threshold rule (this is what the naive baseline gets wrong)
  - rows are emitted in TIMESTAMP ORDER and the fraud rate drifts over the
    window, so a temporal train/test split is both possible and meaningful

DEFENSE-ONLY: this generator produces fictitious data for testing a detector.
It contains no real payment data and models no real-world evasion technique.
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

# ---------------------------------------------------------------- vocabularies

# Legit-heavy email domains (mirrors real IEEE-CIS P_emaildomain values)
COMMON_EMAIL = [
    "gmail.com", "yahoo.com", "hotmail.com", "anonymous.com", "aol.com",
    "outlook.com", "comcast.net", "icloud.com", "live.com", "msn.com",
    "verizon.net", "att.net", "bellsouth.net", "me.com", "optonline.net",
]
COMMON_EMAIL_P = [0.42, 0.17, 0.09, 0.07, 0.05, 0.04, 0.03, 0.03,
                  0.025, 0.02, 0.02, 0.015, 0.01, 0.01, 0.01]

# Throwaway / disposable domains: over-represented in the fraud population
DISPOSABLE_EMAIL = [
    "mail.com", "protonmail.com", "gmx.de", "web.de", "yandex.ru",
    "mail.ru", "hushmail.com", "temp-mail.org", "guerrillamail.com",
]

PRODUCT_CD = ["W", "C", "R", "H", "S"]
PRODUCT_CD_P = [0.74, 0.12, 0.06, 0.05, 0.03]

CARD4 = ["visa", "mastercard", "american express", "discover"]
CARD4_P = [0.65, 0.30, 0.03, 0.02]
CARD6 = ["debit", "credit", "debit or credit", "charge card"]
CARD6_P = [0.74, 0.25, 0.005, 0.005]

DEVICE_TYPE = ["desktop", "mobile"]
DEVICE_INFO_COMMON = [
    "Windows", "iOS Device", "MacOS", "Trident/7.0", "rv:11.0",
    "SM-J700M Build/MMB29K", "SAMSUNG SM-G532M Build/MMB29T",
    "Moto G (4)", "rv:57.0", "Linux", "ALE-L23 Build/HuaweiALE-L23",
]
# Small pool of devices reused by the simulated fraud rings
DEVICE_INFO_RING = [
    "rv:48.0", "SM-G610M Build/MMB29K", "Blade V6 Build/LRX22G",
    "hi6210sft Build/MRA58K",
]

M_COLS = [f"M{i}" for i in range(1, 10)]
C_COLS = [f"C{i}" for i in range(1, 15)]
D_COLS = [f"D{i}" for i in range(1, 16)]
# A representative slice of the V1..V339 block. The real dataset has all 339;
# the feature layer selects columns by name so both shapes work unchanged.
V_COLS = [f"V{i}" for i in (12, 13, 30, 34, 45, 62, 70, 78, 87, 91, 94,
                            130, 133, 143, 165, 187, 201, 234, 257, 283, 294, 310)]

ID_NUM_COLS = [f"id_{i:02d}" for i in range(1, 12)]      # numeric id block
ID_CAT_COLS = [f"id_{i:02d}" for i in range(12, 39)]     # mostly categorical


def _choice(rng, values, size, p=None):
    """Object-dtype choice so we can assign None (missing) into the array.

    Probabilities are re-normalised so the hand-written weight tables above do
    not have to sum to exactly 1.0.
    """
    if p is not None:
        p = np.asarray(p, dtype=float)
        p = p / p.sum()
    return rng.choice(np.array(values, dtype=object), size=size, p=p)


def generate(
    n_rows: int = 120_000,
    fraud_rate: float = 0.035,
    seed: int = 42,
    identity_coverage: float = 0.25,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (transaction_df, identity_df) mirroring the Kaggle file split."""
    rng = np.random.default_rng(seed)

    # ------------------------------------------------------------- timestamps
    # IEEE-CIS TransactionDT is "seconds since an unspecified reference point",
    # spanning ~6 months. We reproduce that exactly.
    span_seconds = 182 * 24 * 3600
    dt = np.sort(rng.uniform(86_400, 86_400 + span_seconds, size=n_rows))
    # Progress in [0,1] through the observation window, used to drift the fraud
    # rate over time. Non-stationarity is what makes a temporal split non-trivial.
    progress = (dt - dt.min()) / (dt.max() - dt.min())

    # ------------------------------------------------------------ fraud label
    drift = 0.7 + 0.7 * progress          # ~0.7x early, ~1.4x late
    p_fraud = np.clip(fraud_rate * drift, 0.0, 0.5)
    is_fraud = (rng.random(n_rows) < p_fraud).astype(np.int8)
    fr = is_fraud == 1
    n_fraud = int(fr.sum())
    n_legit = n_rows - n_fraud

    df = pd.DataFrame({
        "TransactionID": np.arange(2_987_000, 2_987_000 + n_rows, dtype=np.int64),
        "isFraud": is_fraud,
        "TransactionDT": dt.astype(np.int64),
    })

    # ---------------------------------------------------------------- amounts
    # Amounts are generated at INR scale (median legit ~Rs 2,000), because the
    # cost model prices a false negative in rupees. The real IEEE-CIS
    # TransactionAmt is USD-scale (median ~68); config.AMOUNT_TO_INR converts
    # it, so both datasets feed the same rupee cost model.
    #
    # Fraud is shifted higher and fatter-tailed, but overlaps the legit tail
    # heavily, so amount alone is a weak classifier by construction.
    amt = np.empty(n_rows)
    amt[~fr] = rng.lognormal(mean=7.6, sigma=1.05, size=n_legit)
    amt[fr] = rng.lognormal(mean=8.4, sigma=1.25, size=n_fraud)
    # 18% of fraud is low-value "card testing" probing. Breaks amount rules.
    card_testing = fr & (rng.random(n_rows) < 0.18)
    amt[card_testing] = rng.uniform(1.0, 60.0, size=int(card_testing.sum()))
    df["TransactionAmt"] = np.round(amt, 3)

    # ------------------------------------------------------------- ProductCD
    prod = _choice(rng, PRODUCT_CD, n_rows, PRODUCT_CD_P)
    flip = fr & (rng.random(n_rows) < 0.45)
    prod[flip] = _choice(rng, ["C", "S", "R"], int(flip.sum()), [0.7, 0.2, 0.1])
    df["ProductCD"] = prod

    # ------------------------------------------------------------------ cards
    # card1: broad space for legit; fraud rings reuse a pool of ~120 values.
    card1 = rng.integers(1000, 18500, size=n_rows)
    ring_cards = rng.integers(1000, 18500, size=120)
    ring_hit = fr & (rng.random(n_rows) < 0.55)
    card1[ring_hit] = rng.choice(ring_cards, size=int(ring_hit.sum()))
    df["card1"] = card1

    card2 = rng.integers(100, 601, size=n_rows).astype("float32")
    card2[rng.random(n_rows) < 0.015] = np.nan
    df["card2"] = card2

    card3 = np.where(rng.random(n_rows) < 0.9, 150.0,
                     rng.choice([185.0, 144.0, 119.0], size=n_rows)).astype("float32")
    df["card3"] = card3
    df["card4"] = _choice(rng, CARD4, n_rows, CARD4_P)

    card5 = rng.choice([226.0, 224.0, 166.0, 102.0, 117.0, 138.0],
                       size=n_rows).astype("float32")
    card5[rng.random(n_rows) < 0.02] = np.nan
    df["card5"] = card5

    card6 = _choice(rng, CARD6, n_rows, CARD6_P)
    c6flip = fr & (rng.random(n_rows) < 0.4)
    card6[c6flip] = "credit"
    df["card6"] = card6

    # ------------------------------------------------------------- addresses
    addr1 = rng.integers(100, 541, size=n_rows).astype("float32")
    ring_addr = rng.integers(100, 541, size=25).astype("float32")
    addr_hit = fr & (rng.random(n_rows) < 0.5)
    addr1[addr_hit] = rng.choice(ring_addr, size=int(addr_hit.sum()))
    addr1[rng.random(n_rows) < 0.11] = np.nan
    df["addr1"] = addr1

    addr2 = np.full(n_rows, 87.0, dtype="float32")
    addr2[rng.random(n_rows) < 0.05] = 60.0
    addr2[rng.random(n_rows) < 0.11] = np.nan
    df["addr2"] = addr2

    # ------------------------------------------------------------- distances
    dist1 = rng.exponential(60, size=n_rows).astype("float32")
    dist1[fr] = rng.exponential(220, size=n_fraud).astype("float32")
    dist1[rng.random(n_rows) < 0.60] = np.nan
    df["dist1"] = np.round(dist1, 1)

    dist2 = rng.exponential(120, size=n_rows).astype("float32")
    dist2[rng.random(n_rows) < 0.93] = np.nan
    df["dist2"] = np.round(dist2, 1)

    # ---------------------------------------------------------- email domains
    p_email = _choice(rng, COMMON_EMAIL, n_rows, COMMON_EMAIL_P)
    disp_hit = fr & (rng.random(n_rows) < 0.50)
    p_email[disp_hit] = _choice(rng, DISPOSABLE_EMAIL, int(disp_hit.sum()))
    # A small share of legit users also use those domains -> no free lunch.
    legit_disp = (~fr) & (rng.random(n_rows) < 0.035)
    p_email[legit_disp] = _choice(rng, DISPOSABLE_EMAIL, int(legit_disp.sum()))
    p_email[rng.random(n_rows) < 0.16] = None
    df["P_emaildomain"] = p_email

    r_email = p_email.copy()
    r_diff = fr & (rng.random(n_rows) < 0.6)      # mule recipient accounts
    r_email[r_diff] = _choice(rng, DISPOSABLE_EMAIL + COMMON_EMAIL, int(r_diff.sum()))
    r_email[rng.random(n_rows) < 0.76] = None
    df["R_emaildomain"] = r_email

    # ------------------------------------------- C counters (velocity blocks)
    for c in C_COLS:
        base = rng.gamma(shape=1.2, scale=1.6, size=n_rows)
        base[fr] = rng.gamma(shape=2.6, scale=3.4, size=n_fraud)   # burst activity
        df[c] = np.round(base, 1).astype("float32")

    # ------------------------------------------- D counters (account age etc.)
    for d in D_COLS:
        base = rng.gamma(shape=2.2, scale=110.0, size=n_rows)
        base[fr] = rng.gamma(shape=1.0, scale=22.0, size=n_fraud)  # young accounts
        base[rng.random(n_rows) < 0.35] = np.nan
        df[d] = np.round(base, 1).astype("float32")

    # ----------------------------------------------------------- M match flags
    for m in M_COLS:
        vals = _choice(rng, ["T", "F"], n_rows, [0.78, 0.22])
        mf = fr & (rng.random(n_rows) < 0.55)
        vals[mf] = "F"                    # identity checks fail more often for fraud
        vals[rng.random(n_rows) < 0.30] = None
        df[m] = vals
    # M4 is M0/M1/M2 in the real data, not T/F
    m4 = _choice(rng, ["M0", "M1", "M2"], n_rows, [0.5, 0.3, 0.2])
    m4[rng.random(n_rows) < 0.47] = None
    df["M4"] = m4

    # -------------------------------------------------------------- V columns
    for v in V_COLS:
        base = rng.normal(0.6, 1.0, size=n_rows)
        base[fr] += rng.normal(0.45, 1.3, size=n_fraud)   # weak diffuse signal
        base[rng.random(n_rows) < 0.13] = np.nan
        df[v] = np.round(base, 3).astype("float32")

    # --------------------------------------------------------- identity table
    # Only a subset of transactions carry identity data (true in Kaggle too),
    # and fraud is over-represented among the rows that do.
    has_id = rng.random(n_rows) < identity_coverage
    has_id |= fr & (rng.random(n_rows) < 0.45)
    idx = np.flatnonzero(has_id)
    n_id = idx.size
    id_fr = fr[idx]
    n_id_fr = int(id_fr.sum())

    ident = pd.DataFrame({"TransactionID": df["TransactionID"].to_numpy()[idx]})
    for c in ID_NUM_COLS:
        base = rng.normal(0.0, 25.0, size=n_id)
        base[id_fr] = rng.normal(18.0, 35.0, size=n_id_fr)
        base[rng.random(n_id) < 0.2] = np.nan
        ident[c] = np.round(base, 1).astype("float32")

    for c in ID_CAT_COLS:
        vals = _choice(rng, ["Found", "NotFound", "New", "Unknown"], n_id,
                       [0.55, 0.25, 0.12, 0.08])
        f2 = id_fr & (rng.random(n_id) < 0.5)
        vals[f2] = _choice(rng, ["NotFound", "New"], int(f2.sum()))
        vals[rng.random(n_id) < 0.4] = None
        ident[c] = vals

    dev_type = _choice(rng, DEVICE_TYPE, n_id, [0.55, 0.45])
    dt_flip = id_fr & (rng.random(n_id) < 0.5)
    dev_type[dt_flip] = "mobile"
    ident["DeviceType"] = dev_type

    dev_info = _choice(rng, DEVICE_INFO_COMMON, n_id)
    ring_dev = id_fr & (rng.random(n_id) < 0.6)
    dev_info[ring_dev] = _choice(rng, DEVICE_INFO_RING, int(ring_dev.sum()))
    dev_info[rng.random(n_id) < 0.18] = None
    ident["DeviceInfo"] = dev_info

    return df, ident


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate synthetic IEEE-CIS-shaped data")
    ap.add_argument("--rows", type=int, default=120_000)
    ap.add_argument("--fraud-rate", type=float, default=0.035)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", type=str,
                    default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                         "synthetic"))
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    txn, ident = generate(args.rows, args.fraud_rate, args.seed)

    tp = os.path.join(args.out_dir, "train_transaction.csv")
    ip = os.path.join(args.out_dir, "train_identity.csv")
    txn.to_csv(tp, index=False)
    ident.to_csv(ip, index=False)

    n_fraud = int(txn["isFraud"].sum())
    half = len(txn) // 2
    print("=" * 70)
    print("SYNTHETIC DATA GENERATED (IEEE-CIS compatible schema)")
    print("=" * 70)
    print(f"  transactions  : {len(txn):,}  ({txn.shape[1]} columns)")
    print(f"  identity rows : {len(ident):,}  ({ident.shape[1]} columns)")
    print(f"  fraud         : {n_fraud:,}  ({n_fraud / len(txn):.3%})")
    print(f"  amount        : min {txn.TransactionAmt.min():.2f} | "
          f"median {txn.TransactionAmt.median():.2f} | "
          f"max {txn.TransactionAmt.max():,.2f}")
    span_days = (txn.TransactionDT.max() - txn.TransactionDT.min()) / 86400
    print(f"  time span     : {span_days:.0f} days (rows are timestamp-sorted)")
    print(f"  fraud rate    : 1st half {txn.isFraud[:half].mean():.3%} | "
          f"2nd half {txn.isFraud[half:].mean():.3%}   (drift is intentional)")
    print(f"  -> {tp}")
    print(f"  -> {ip}")


if __name__ == "__main__":
    main()
