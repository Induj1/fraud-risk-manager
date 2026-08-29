"""
Synthetic IEEE-CIS-shaped transaction data generator.

Purpose: let the ENTIRE pipeline (detector -> verifier -> explainer -> API ->
dashboard) be built, run and demoed with zero external dependencies, before
anyone downloads the real Kaggle data.

Column names are deliberately Kaggle-compatible (train_transaction.csv +
train_identity.csv schema) so that swapping to the real IEEE-CIS dataset is a
single path change in src/config.py, nothing else.

GENERATIVE MODEL - and why it is built this way
-----------------------------------------------
A first version of this generator drew each feature block from one
distribution for fraud and a different one for legit. XGBoost scored
ROC-AUC 1.0000 on it. That is a broken benchmark, not a good model: with ~50
independently-shifted columns the label becomes exactly recoverable, and every
downstream number (threshold, escalation rate, robustness) turns meaningless.

So features are NOT generated from the label. Each transaction gets a latent
risk factor z ~ N(0,1), and:

    P(fraud | z) = sigmoid(A*z + b + drift(t))

Every feature is then drawn conditional on z THROUGH INDEPENDENT NOISE, so
each column is only a blurry view of z. Two consequences that matter:

  1. There is a real Bayes error. Even a perfect estimate of z cannot classify
     better than ROC-AUC ~0.93, because the label is stochastic given z. Some
     fraud genuinely looks ordinary, and some good customers genuinely look
     terrible - which is exactly why a false-positive cost exists at all.
  2. No single feature is decisive. The model must combine weak evidence,
     which is what makes SHAP explanations and the two-model agreement gate
     worth having in the first place.

Fraud still correlates with what it correlates with in the real world - higher
amounts, disposable email domains, a small shared pool of card / device /
address identifiers (coordinated rings), elevated velocity counters (C1..C14)
and short account age (D1..D15) - but only through z, and only noisily.

Other deliberate realism constraints:
  - class imbalance ~3.5% fraud
  - a slice of high-risk traffic is low-value "card testing", which defeats
    any pure amount-threshold rule (this is what the naive baseline gets wrong)
  - amounts are at INR scale, because the cost model prices losses in rupees
  - rows are emitted in TIMESTAMP ORDER and the fraud rate drifts across the
    window, so a temporal split is both possible and meaningful

DEFENSE-ONLY: this generator produces fictitious data for testing a detector.
It contains no real payment data and models no real-world evasion technique.
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

# ---------------------------------------------------------------- vocabularies

COMMON_EMAIL = [
    "gmail.com", "yahoo.com", "hotmail.com", "anonymous.com", "aol.com",
    "outlook.com", "comcast.net", "icloud.com", "live.com", "msn.com",
    "verizon.net", "att.net", "bellsouth.net", "me.com", "optonline.net",
]
COMMON_EMAIL_P = [0.42, 0.17, 0.09, 0.07, 0.05, 0.04, 0.03, 0.03,
                  0.025, 0.02, 0.02, 0.015, 0.01, 0.01, 0.01]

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
DEVICE_INFO_RING = [
    "rv:48.0", "SM-G610M Build/MMB29K", "Blade V6 Build/LRX22G",
    "hi6210sft Build/MRA58K",
]

M_COLS = [f"M{i}" for i in range(1, 10)]
C_COLS = [f"C{i}" for i in range(1, 15)]
D_COLS = [f"D{i}" for i in range(1, 16)]
V_COLS = [f"V{i}" for i in (12, 13, 30, 34, 45, 62, 70, 78, 87, 91, 94,
                            130, 133, 143, 165, 187, 201, 234, 257, 283, 294, 310)]

ID_NUM_COLS = [f"id_{i:02d}" for i in range(1, 12)]
ID_CAT_COLS = [f"id_{i:02d}" for i in range(12, 39)]

# --------------------------------------------------------- latent risk model
# A controls how much of the label the latent factor explains. A=2.5 puts the
# theoretical ROC-AUC ceiling near 0.93, in the same range as the real
# IEEE-CIS competition (winning solutions land around 0.945).
LATENT_STRENGTH = 2.5
# How much the fraud rate drifts across the observation window, in logits.
DRIFT_LOGITS = 0.8
# Coordinated fraud rings: each is active in a short time window and reuses a
# small pool of cards / one device / one address, creating the entity
# persistence that makes a temporal split necessary.
N_RINGS = 40
RING_JOIN_RATE = 0.035        # share of in-window traffic belonging to the ring


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _choice(rng, values, size, p=None):
    """Object-dtype choice so we can assign None (missing) into the array."""
    if p is not None:
        p = np.asarray(p, dtype=float)
        p = p / p.sum()
    return rng.choice(np.array(values, dtype=object), size=size, p=p)


def _blur(rng, z, noise):
    """A noisy view of the latent risk factor. Each feature gets its own."""
    return z + rng.normal(0.0, noise, size=z.shape)


def _solve_intercept(z, drift, target_rate):
    """Bisect for the intercept b that yields the requested overall fraud rate."""
    lo, hi = -25.0, 10.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if _sigmoid(LATENT_STRENGTH * z + mid + drift).mean() < target_rate:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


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
    progress = (dt - dt.min()) / (dt.max() - dt.min())

    # ------------------------------------------------- latent risk and label
    z = rng.normal(0.0, 1.0, size=n_rows)

    # ---------------------------------------------- time-windowed fraud rings
    # Real fraud is bursty and entity-persistent: a ring acquires a batch of
    # stolen cards, runs them from a handful of devices over a few days, then
    # goes quiet. That temporal locality is exactly what a random train/test
    # split leaks - half a ring's transactions land in train, the model
    # memorises the card and device identifiers, and scores the other half of
    # the SAME ring in test. A temporal split keeps a ring whole on one side.
    #
    # Without this structure the leakage demo shows no effect (measured: the
    # first version of this generator drew every transaction independently and
    # a random split inflated ROC-AUC by only +0.005).
    ring_id = np.full(n_rows, -1, dtype=np.int32)
    ring_start = rng.uniform(0.0, 0.95, size=N_RINGS)
    ring_duration = rng.uniform(0.015, 0.060, size=N_RINGS)   # ~3-11 days each
    ring_cards = [rng.integers(1000, 18500, size=rng.integers(4, 12))
                  for _ in range(N_RINGS)]
    ring_addrs = rng.integers(100, 541, size=N_RINGS).astype("float32")
    ring_devices = _choice(rng, DEVICE_INFO_RING, N_RINGS)
    ring_emails = _choice(rng, DISPOSABLE_EMAIL, N_RINGS)

    for r in range(N_RINGS):
        in_window = (progress >= ring_start[r]) & (progress < ring_start[r] + ring_duration[r])
        candidates = np.flatnonzero(in_window & (ring_id < 0))
        joined = candidates[rng.random(candidates.size) < RING_JOIN_RATE]
        ring_id[joined] = r

    in_ring = ring_id >= 0
    # Ring traffic is much higher risk, but not deterministically fraudulent -
    # rings also push legitimate-looking test transactions through.
    z[in_ring] += rng.normal(1.8, 0.7, size=int(in_ring.sum()))

    drift = DRIFT_LOGITS * (progress - 0.5)      # fraud rate rises over time
    b = _solve_intercept(z, drift, fraud_rate)
    p_fraud = _sigmoid(LATENT_STRENGTH * z + b + drift)
    is_fraud = (rng.random(n_rows) < p_fraud).astype(np.int8)

    df = pd.DataFrame({
        "TransactionID": np.arange(2_987_000, 2_987_000 + n_rows, dtype=np.int64),
        "isFraud": is_fraud,
        "TransactionDT": dt.astype(np.int64),
    })

    # ---------------------------------------------------------------- amounts
    # Amounts are at INR scale (median legit ~Rs 2,000) because the cost model
    # prices a false negative in rupees. The real IEEE-CIS TransactionAmt is
    # USD-scale (median ~68); config.AMOUNT_TO_INR converts it, so both
    # datasets feed the same rupee cost model.
    z_amt = _blur(rng, z, 1.0)
    amt = rng.lognormal(mean=7.6 + 0.42 * z_amt, sigma=1.05)

    # Low-value "card testing": high-risk traffic probing a stolen card with a
    # tiny charge first. Concentrated at high z, so the naive
    # "block everything above the 95th percentile amount" rule misses it
    # entirely - that is precisely the baseline's blind spot.
    probe = rng.random(n_rows) < 0.22 * _sigmoid(2.0 * z - 0.5)
    amt[probe] = rng.uniform(1.0, 60.0, size=int(probe.sum()))
    df["TransactionAmt"] = np.round(amt, 3)

    # ------------------------------------------------------------- ProductCD
    prod = _choice(rng, PRODUCT_CD, n_rows, PRODUCT_CD_P)
    flip = rng.random(n_rows) < _sigmoid(1.0 * _blur(rng, z, 1.2) - 1.8)
    prod[flip] = _choice(rng, ["C", "S", "R"], int(flip.sum()), [0.7, 0.2, 0.1])
    df["ProductCD"] = prod

    # ------------------------------------------------------------------ cards
    # card1: broad space normally; high-risk traffic reuses a pool of ~120
    # values, simulating a ring cycling through stolen instruments.
    card1 = rng.integers(1000, 18500, size=n_rows)
    # Benign repeat customers: a persistent pool of returning cards, so that
    # "this card1 has been seen before" is not by itself a fraud signal.
    regulars = rng.integers(1000, 18500, size=max(n_rows // 40, 50))
    repeat = rng.random(n_rows) < 0.35
    card1[repeat] = rng.choice(regulars, size=int(repeat.sum()))
    # Ring members cycle through their ring's small stolen-card pool.
    for r in range(N_RINGS):
        members = np.flatnonzero(ring_id == r)
        if members.size:
            card1[members] = rng.choice(ring_cards[r], size=members.size)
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
    c6flip = rng.random(n_rows) < _sigmoid(0.7 * _blur(rng, z, 1.4) - 1.2)
    card6[c6flip] = "credit"
    df["card6"] = card6

    # ------------------------------------------------------------- addresses
    addr1 = rng.integers(100, 541, size=n_rows).astype("float32")
    addr1[in_ring] = ring_addrs[ring_id[in_ring]]      # one billing area per ring
    addr1[rng.random(n_rows) < 0.11] = np.nan
    df["addr1"] = addr1

    addr2 = np.full(n_rows, 87.0, dtype="float32")
    addr2[rng.random(n_rows) < 0.05] = 60.0
    addr2[rng.random(n_rows) < 0.11] = np.nan
    df["addr2"] = addr2

    # ------------------------------------------------------------- distances
    dist1 = rng.exponential(60.0 * np.exp(0.55 * _blur(rng, z, 1.3))).astype("float32")
    dist1[rng.random(n_rows) < 0.60] = np.nan
    df["dist1"] = np.round(dist1, 1)

    dist2 = rng.exponential(120, size=n_rows).astype("float32")
    dist2[rng.random(n_rows) < 0.93] = np.nan
    df["dist2"] = np.round(dist2, 1)

    # ---------------------------------------------------------- email domains
    p_email = _choice(rng, COMMON_EMAIL, n_rows, COMMON_EMAIL_P)
    disp_hit = rng.random(n_rows) < _sigmoid(1.15 * _blur(rng, z, 1.2) - 2.2)
    p_email[disp_hit] = _choice(rng, DISPOSABLE_EMAIL, int(disp_hit.sum()))
    # Ring members share one throwaway provider (mass-registered mailboxes).
    ring_mail_hit = in_ring & (rng.random(n_rows) < 0.75)
    p_email[ring_mail_hit] = ring_emails[ring_id[ring_mail_hit]]
    p_email[rng.random(n_rows) < 0.16] = None
    df["P_emaildomain"] = p_email

    r_email = p_email.copy()
    r_diff = rng.random(n_rows) < _sigmoid(0.9 * _blur(rng, z, 1.4) - 1.1)
    r_email[r_diff] = _choice(rng, DISPOSABLE_EMAIL + COMMON_EMAIL, int(r_diff.sum()))
    r_email[rng.random(n_rows) < 0.76] = None
    df["R_emaildomain"] = r_email

    # ------------------------------------------- C counters (velocity blocks)
    # Each C column is an independently-blurred view of z, so no single counter
    # gives the answer away; the model has to pool them.
    for c in C_COLS:
        base = rng.gamma(shape=1.3, scale=1.6, size=n_rows)
        df[c] = np.round(base * np.exp(0.42 * _blur(rng, z, 1.8)), 1).astype("float32")

    # ------------------------------------------- D counters (account age etc.)
    for d in D_COLS:
        base = rng.gamma(shape=2.2, scale=110.0, size=n_rows)
        vals = base * np.exp(-0.40 * _blur(rng, z, 1.8))
        vals[rng.random(n_rows) < 0.35] = np.nan
        df[d] = np.round(vals, 1).astype("float32")

    # ----------------------------------------------------------- M match flags
    for m in M_COLS:
        p_fail = _sigmoid(0.75 * _blur(rng, z, 1.6) - 1.0)
        vals = np.where(rng.random(n_rows) < p_fail, "F", "T").astype(object)
        vals[rng.random(n_rows) < 0.30] = None
        df[m] = vals
    m4 = _choice(rng, ["M0", "M1", "M2"], n_rows, [0.5, 0.3, 0.2])
    m4[rng.random(n_rows) < 0.47] = None
    df["M4"] = m4

    # -------------------------------------------------------------- V columns
    for v in V_COLS:
        vals = rng.normal(0.6, 1.0, size=n_rows) + 0.22 * _blur(rng, z, 2.0)
        vals[rng.random(n_rows) < 0.13] = np.nan
        df[v] = np.round(vals, 3).astype("float32")

    # --------------------------------------------------------- identity table
    # Only a subset of transactions carry identity data (true in Kaggle too),
    # and higher-risk traffic is over-represented among the rows that do.
    has_id = rng.random(n_rows) < identity_coverage * np.exp(0.45 * np.clip(z, -2, 2))
    idx = np.flatnonzero(has_id)
    n_id = idx.size
    z_id = z[idx]

    ident = pd.DataFrame({"TransactionID": df["TransactionID"].to_numpy()[idx]})
    for c in ID_NUM_COLS:
        vals = rng.normal(0.0, 25.0, size=n_id) + 9.0 * _blur(rng, z_id, 1.7)
        vals[rng.random(n_id) < 0.2] = np.nan
        ident[c] = np.round(vals, 1).astype("float32")

    for c in ID_CAT_COLS:
        vals = _choice(rng, ["Found", "NotFound", "New", "Unknown"], n_id,
                       [0.55, 0.25, 0.12, 0.08])
        f2 = rng.random(n_id) < _sigmoid(0.8 * _blur(rng, z_id, 1.6) - 1.2)
        vals[f2] = _choice(rng, ["NotFound", "New"], int(f2.sum()))
        vals[rng.random(n_id) < 0.4] = None
        ident[c] = vals

    dev_type = _choice(rng, DEVICE_TYPE, n_id, [0.55, 0.45])
    dt_flip = rng.random(n_id) < _sigmoid(0.5 * _blur(rng, z_id, 1.6) - 0.9)
    dev_type[dt_flip] = "mobile"
    ident["DeviceType"] = dev_type

    dev_info = _choice(rng, DEVICE_INFO_COMMON, n_id)
    ring_dev = rng.random(n_id) < _sigmoid(1.1 * _blur(rng, z_id, 1.3) - 1.9)
    dev_info[ring_dev] = _choice(rng, DEVICE_INFO_RING, int(ring_dev.sum()))
    # A ring runs everything off one or two handsets.
    id_ring = ring_id[idx]
    on_ring_device = (id_ring >= 0) & (rng.random(n_id) < 0.8)
    dev_info[on_ring_device] = ring_devices[id_ring[on_ring_device]]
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
    fraud_amt = txn.loc[txn.isFraud == 1, "TransactionAmt"]
    print("=" * 70)
    print("SYNTHETIC DATA GENERATED (IEEE-CIS compatible schema)")
    print("=" * 70)
    print(f"  transactions  : {len(txn):,}  ({txn.shape[1]} columns)")
    print(f"  identity rows : {len(ident):,}  ({ident.shape[1]} columns)")
    print(f"  fraud         : {n_fraud:,}  ({n_fraud / len(txn):.3%})")
    print(f"  amount        : median legit Rs "
          f"{txn.loc[txn.isFraud == 0, 'TransactionAmt'].median():,.0f} | "
          f"median fraud Rs {fraud_amt.median():,.0f}")
    print(f"  fraud exposure: Rs {fraud_amt.sum():,.0f} at risk")
    span_days = (txn.TransactionDT.max() - txn.TransactionDT.min()) / 86400
    print(f"  time span     : {span_days:.0f} days (rows are timestamp-sorted)")
    print(f"  fraud rate    : 1st half {txn.isFraud[:half].mean():.3%} | "
          f"2nd half {txn.isFraud[half:].mean():.3%}   (drift is intentional)")
    print(f"  latent model  : P(fraud|z)=sigmoid({LATENT_STRENGTH}*z + b + drift), "
          f"features are noisy views of z")
    print(f"  -> {tp}")
    print(f"  -> {ip}")


if __name__ == "__main__":
    main()
