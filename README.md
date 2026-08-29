# Fraud Risk Manager

**Razorpay AI Buildathon 2026 — Track 02 (AI Risk Manager)**

A working **detector**, **verifier** and **auto-responder** for card-not-present
payment fraud, wired into one pipeline. Every autonomous action is explainable
(SHAP), bounded (two independently-trained models must agree), and written to a
hash-chained append-only audit log before it is returned.

The decision threshold is chosen to **minimise expected loss in rupees**, not to
maximise F1 or accuracy — on a 96.3% / 3.7% class split, accuracy is a
meaningless objective and F1 is an actively expensive one.

---

## Headline results

Held-out test set: the **latest 30% of transactions by timestamp** (36,000 rows),
scored once. Full methodology and limitations in
**[EVALUATION_METHODOLOGY.md](EVALUATION_METHODOLOGY.md)**.

| Strategy | Precision | Recall | F1 | Total cost | vs baseline |
|---|---|---|---|---|---|
| Approve everything | — | 0.000 | — | ₹1,13,78,066 | — |
| Block everything | 0.037 | 1.000 | 0.072 | ₹51,98,250 | — |
| **Naive baseline** (amount > p95) | 0.131 | 0.174 | 0.150 | ₹41,89,509 | — |
| Detector @ F1-optimal | 0.505 | 0.457 | **0.479** | ₹49,43,556 | −18.0% ❌ |
| **Detector @ cost-optimal** ← deployed | 0.165 | **0.862** | 0.277 | **₹17,28,611** | **+58.7%** ✅ |

> ## Savings vs the naive baseline: **₹24,60,898 (58.7% cheaper)**
> Ranking quality: **ROC-AUC 0.925**, **PR-AUC 0.492** (base rate 0.037)

**The finding that matters most:** tuning the threshold for F1 instead of cost
would have cost **₹32,14,944 more — 2.9× the total loss** — while looking better
on every conventional metric. F1 prices a missed ₹80,000 fraud and a
wrongly-declined ₹200 payment identically. The business does not.

### The agreement gate is what makes it deployable

| | Detector alone | With verifier gate |
|---|---|---|
| Auto-blocked | 7,010 (**19.5%** of traffic) | **970 (2.7%)** |
| Sent to human review | 0 | 6,040 |
| Legitimate customers spared a wrong auto-decline | — | **5,221** |

A 19.5% auto-decline rate would not survive contact with a payments business.
The gate cuts it to 2.7% without releasing a single fraudulent transaction —
escalations are held for a human, not allowed through.

| Action | Share of traffic | Fraud rate | Lift |
|---|---|---|---|
| `AUTO_BLOCK` | 2.7% | **35.05%** | 9.4× |
| `ESCALATE_TO_REVIEW` | 18.6% | 12.40% | 3.3× |
| `AUTO_ALLOW` | 78.7% | **0.61%** | 0.2× |

---

## Architecture

```
                          ┌──────────────────────┐
   raw transaction ──────▶│   features.py        │  fit on TRAIN only;
   (API or batch)         │  FeatureEngineer     │  identical code path for
                          └──────────┬───────────┘  training and serving
                                     │              (verified: 0 skew / 139 feats)
                    ┌────────────────┴────────────────┐
                    ▼                                 ▼
       ┌────────────────────────┐        ┌────────────────────────┐
       │  DETECTOR              │        │  VERIFIER              │
       │  XGBoost (supervised)  │        │  IsolationForest       │
       │  "does this match      │        │  (UNSUPERVISED —       │
       │   known fraud?"        │        │   never sees a label)  │
       │                        │        │  "does this look like  │
       │  → fraud probability   │        │   anything we normally │
       └───────────┬────────────┘        │   see?" → anomaly score│
                   │                     └───────────┬────────────┘
                   │   correlation between them: 0.342 (independent by design)
                   └────────────────┬────────────────┘
                                    ▼
                    ┌───────────────────────────────┐
                    │      AGREEMENT GATE           │
                    │  both HIGH   → AUTO_BLOCK     │
                    │  both LOW    → AUTO_ALLOW     │
                    │  DISAGREE    → ESCALATE       │  ← never resolved by
                    └───────────────┬───────────────┘    picking a model
                                    ▼
                    ┌───────────────────────────────┐
                    │  explain.py — TreeSHAP        │  top-3 contributions
                    │  additivity verified 4.3e-06  │  + deterministic
                    └───────────────┬───────────────┘    plain-language summary
                                    ▼
                    ┌───────────────────────────────┐
                    │  audit_log.jsonl              │  append-only,
                    │  SHA-256 hash-chained         │  written BEFORE returning
                    └───────────────┬───────────────┘
                                    ▼
                     api.py  ──────────────▶  dashboard/ (Next.js)
                     /score /audit-log            live feed · running totals
                     /metrics /health             · interactive scorer
```

---

## Quickstart

Runs end to end with **no external data download**. Python 3.10+ and Node 18+.

```bash
pip install -r requirements.txt

python data/generate_synthetic_data.py     # 1. synthetic IEEE-CIS-shaped data
python -m src.train_detector --leakage-demo #  2. XGBoost + cost threshold sweep
python -m src.verifier                     # 3. Isolation Forest + agreement gate
python -m src.explain                      # 4. SHAP explanations (smoke test)
python -m src.pipeline                     # 5. replay held-out traffic → audit log
python -m src.evaluate                     # 6. charts + robustness + sensitivity
```

Then the service and the dashboard:

```bash
uvicorn api:app --port 8000
```
```bash
cd dashboard && npm install && npm run dev   # http://localhost:3000
```

### Using the real IEEE-CIS data instead

Download `train_transaction.csv` and `train_identity.csv` from
[the Kaggle competition](https://www.kaggle.com/c/ieee-fraud-detection) into
`data/ieee/`, then change **one line** in `src/config.py`:

```python
DATA_DIR = os.path.join(ROOT, "data", "ieee")
AMOUNT_TO_INR = 85.0    # IEEE-CIS amounts are USD; the cost model is in rupees
```

Nothing else changes. Column names are Kaggle-compatible throughout and the
feature layer selects columns **by name**, so the 22-V synthetic schema and the
339-V real schema both work unmodified.

---

## API

| Endpoint | Purpose |
|---|---|
| `POST /score` | Score one transaction → action, both model scores, SHAP explanation |
| `GET /audit-log` | The append-only decision trail (`?limit=`, `?since=`, `?action=`) |
| `GET /audit-log/verify` | Recompute the SHA-256 chain; reports the first broken link |
| `GET /metrics` | Running totals: volume, fraud caught, money saved, escalation rate |
| `GET /health` | Liveness, loaded artefacts, active threshold |
| `GET /sample-transaction` | A real held-out row as a fixture for the demo UI |
| `GET /charts/*.png` | The generated evaluation charts |

```bash
curl -X POST localhost:8000/score -H "Content-Type: application/json" -d '{
  "TransactionAmt": 48500, "ProductCD": "C", "card6": "credit",
  "P_emaildomain": "temp-mail.org", "DeviceInfo": "rv:48.0", "C1": 14, "D1": 3
}'
```

Only `TransactionAmt` is required — every other field is optional, because
missingness is itself a fraud signal and XGBoost handles NaN natively.

---

## Repository layout

```
fraud-risk-manager/
├── data/generate_synthetic_data.py   latent-risk generator, Kaggle-compatible schema
├── src/
│   ├── config.py        all paths, costs and thresholds (the one file to edit)
│   ├── costs.py         the rupee cost model + threshold sweep
│   ├── features.py      fit-on-train / transform-anywhere feature layer
│   ├── train_detector.py XGBoost, cost sweep, leakage demo
│   ├── verifier.py      Isolation Forest + agreement gate (+ calibration gate)
│   ├── explain.py       TreeSHAP + deterministic narration
│   ├── pipeline.py      orchestration + hash-chained audit log
│   └── evaluate.py      charts, robustness, FP-cost sensitivity
├── api.py               FastAPI service
├── dashboard/           Next.js + Recharts, built against the live API
├── models/              trained artefacts + JSON reports
├── outputs/             charts, audit_log.jsonl, evaluation_summary.json
└── EVALUATION_METHODOLOGY.md
```

---

## Design decisions, and why

**Why XGBoost over a neural network.** Tabular, heterogeneous, heavily-missing
data is where gradient-boosted trees are strongest; a network needs far more
preprocessing to match them here. GBTs handle NaN natively (missingness is
signal), retrain in seconds when patterns drift, and — decisively — **TreeSHAP
gives exact, fast per-decision attributions**. We verified additivity to
4.3e-06: the explanations provably reconstruct the model's own output. An
approximate attribution over a black box is not good enough when a customer asks
why their payment was declined.

**Why a temporal split.** A random split lets the model train on transactions
that happened *after* the ones it is scored on. Measured here: a random split
inflates PR-AUC from 0.495 to 0.526 (**+6.2% relative**). Fraud rings persist
across neighbouring transactions, so the model memorises ring identifiers and
recognises the same ring in test.

**Why a verifier instead of one model.** A single model's 0.5 is
indistinguishable from a 0.5 produced on traffic it has never seen. The two
models fail differently — one knows what past fraud looked like, the other only
knows what normal looks like — and their correlation is 0.342. Disagreement is
never resolved by trusting one of them, because that would make the second model
decorative. It is treated as evidence that automation is outside the region where
it has earned the right to act alone.

**Why cost-weighted instead of F1-optimal.** F1 weights a missed ₹80,000 fraud
and a wrongly-declined ₹200 payment equally. Measured cost of that choice here:
**₹32,14,944**.

**What we would do with more time or data.** Real IEEE-CIS data first. Then: a
real-time feature store for cross-transaction velocity (where much of the genuine
signal lives, and which single-transaction scoring cannot see); probability
calibration, since `scale_pos_weight=31` deliberately distorts the scores;
per-customer friction cost instead of a flat ₹150; a reviewer-accuracy term and
queue-overflow policy for the escalation band; and scheduled retraining with
drift monitoring, since the fraud rate already drifts 3.2% → 3.9% within a single
six-month window.

**Known limitations** are enumerated honestly — 11 of them, including low
precision by design, a large review queue, the 13-transaction Case B, and the
fact that synthetic data validates a *pipeline*, not a *fraud model*. See
[EVALUATION_METHODOLOGY.md § Known Limitations](EVALUATION_METHODOLOGY.md#known-limitations).

---

## Compliance statement — DEFENSE-ONLY

**This codebase is strictly defensive. Nothing in it can be repurposed to
design, optimise, or evade fraud detection.**

It contains only: a fraud *detector*, an anomaly *verifier*, an *explainer* for
decisions already made, an *auto-responder* that blocks/allows/escalates, and an
*audit log*. There is no attack tooling, no evasion testing, no adversarial
example generation, no probing utility, and no capability that helps anyone get
a fraudulent transaction approved.

Specific choices made in service of this:

- The synthetic generator produces **fictitious** transactions for testing a
  detector. It contains no real payment data and models no real-world evasion
  technique.
- The robustness check perturbs inputs to measure **numerical stability of our
  own decisions**. It is a reliability test, not an evasion search, and it
  deliberately does not optimise perturbations to flip outcomes.
- We explicitly **did not** build adversarial evaluation, and say so in the
  limitations rather than quietly implying robustness we did not test.
- `/sample-transaction` returns held-out rows as demo fixtures and withholds
  ground truth. No endpoint exposes the decision boundary in a form useful for
  probing, and the service is intended to run inside a trusted network.
- The optional LLM hook in `explain.py` is **disabled by default** and may only
  rephrase already-computed SHAP findings; it never sees the transaction, the
  label, or the model, and its output is discarded if it names a feature outside
  the computed top-K.
