# Fraud Risk Manager

**Razorpay AI Buildathon 2026 — Track 02 (AI Risk Manager)**

[![CI](https://github.com/Induj1/fraud-risk-manager/actions/workflows/ci.yml/badge.svg)](https://github.com/Induj1/fraud-risk-manager/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

A working **detector**, **verifier** and **auto-responder** for card-not-present
payment fraud, wired into one pipeline and evaluated on the **real IEEE-CIS
dataset** (590,540 transactions).

Every autonomous action is **explainable** (SHAP, verified faithful to 1e-05),
**bounded** (two independently-trained models must agree), and **logged** to a
hash-chained append-only audit trail before the response returns.

The decision threshold minimises **expected loss in rupees subject to a review
capacity budget** — not accuracy, not F1. On a 96.5% / 3.5% split, accuracy is
meaningless and F1 is actively expensive.

```bash
pip install -r requirements.txt && python run_all.py
uvicorn api:app --port 8000                      # then
cd dashboard && npm install && npm run dev       # http://localhost:3000
```

---

## Headline results

Real IEEE-CIS data. Held-out test set = the **latest 30% of transactions by
timestamp** (177,162 rows), scored once. Full methodology and 12 known
limitations in **[EVALUATION_METHODOLOGY.md](EVALUATION_METHODOLOGY.md)**.

| Strategy | Precision | Recall | F1 | Total cost | vs baseline |
|---|---|---|---|---|---|
| Approve everything | — | 0.000 | — | ₹8,21,53,869 | — |
| Block everything | 0.035 | 1.000 | 0.067 | ₹2,56,55,550 | — |
| **Naive baseline** (amount > p95) | 0.062 | 0.090 | 0.073 | ₹4,51,59,129 | — |
| Detector @ F1-optimal | 0.614 | 0.411 | **0.493** | ₹5,72,83,333 | −26.8% ❌ |
| **Detector @ capacity-capped** ← deployed | 0.196 | **0.711** | 0.307 | **₹2,68,37,702** | **+40.6%** ✅ |

> ## Savings vs the naive baseline: **₹1,83,21,427 (40.6% cheaper)**
> ROC-AUC **0.885** · PR-AUC **0.500** (base rate 0.035) · 456 features · 742 trees
>
> Evaluated on a **temporal** split. A random split would have let us claim
> PR-AUC 0.659 instead of 0.519 — a **26.9% relative overstatement**, measured,
> not assumed.

**The finding that matters most:** tuning the threshold for F1 instead of cost
would have cost **₹3,04,45,631 more — 2.1× the total loss** — while scoring 60%
*higher* F1. F1 prices a missed ₹4,41,235 fraud and a wrongly-declined ₹200
payment identically. The business does not.

### The agreement gate is what makes it deployable

| | Detector alone | With verifier gate |
|---|---|---|
| Auto-blocked | 22,188 (**12.5%** of traffic) | **2,620 (1.5%)** |
| Sent to human review | 0 | 19,568 |
| Legitimate customers spared a wrong auto-decline | — | **16,763** |

| Action | Share of traffic | Fraud rate | Lift |
|---|---|---|---|
| `AUTO_BLOCK` | 1.5% | **59.08%** | 17.1× |
| `ESCALATE_TO_REVIEW` | 14.4% | 11.71% | 3.4× |
| `AUTO_ALLOW` | 84.1% | **1.07%** | 0.3× |

Nearly 6 in 10 auto-blocks are genuine fraud, and no fraudulent transaction is
released — escalations are held for a human, not allowed through. Detector–
verifier score correlation is **0.152**: they are genuinely independent, which
is the entire safety argument.

---

## The product

<p align="center">
  <img src="docs/screenshots/01-overview.png" alt="Fraud Overview: metric strip, live decision feed and risk evaluation panel" width="100%">
</p>

Operations console built in Next.js + TypeScript against the live API — no mock
data anywhere. Five working views: **Overview**, **Transactions**, **Rules**
(the agreement-gate truth table and live thresholds), **Models** (held-out
evaluation and every chart), and **Audit Logs** (live hash-chain verification).

<table>
<tr>
<td width="50%"><img src="docs/screenshots/02-risk-analysis.png" alt="Risk analysis result with dual-model scores and SHAP contributions" width="100%"></td>
<td width="50%"><img src="docs/screenshots/03-decision-trace.png" alt="Decision trace timeline with measured per-stage timings and hash chain" width="100%"></td>
</tr>
<tr>
<td><b>Risk analysis.</b> Risk meter against the deployed threshold, both model
scores, the agreement verdict, and the top-3 SHAP contributions with direction
and share of evidence — taken verbatim from the API, never written by the
frontend.</td>
<td><b>Decision trace.</b> Received → features → detector → verifier → decision
→ logged, with <i>measured</i> per-stage durations (the pipeline records them
with a perf counter), plus the record's place in the SHA-256 hash chain.</td>
</tr>
</table>

<table>
<tr>
<td width="50%"><img src="docs/screenshots/04-rules.png" alt="Decision policy: agreement gate truth table, active thresholds and cost model" width="100%"></td>
<td width="50%"><img src="docs/screenshots/06-audit-logs.png" alt="Audit log with live chain verification" width="100%"></td>
</tr>
<tr>
<td><b>Rules.</b> The policy actually in force, read from <code>/health</code> —
the gate truth table, the deployed threshold and the cost model.</td>
<td><b>Audit logs.</b> Recomputes every SHA-256 link on demand and reports the
first broken one.</td>
</tr>
</table>

Regenerate these with `python docs/capture_screenshots.py`.

---

## Architecture

```
                          ┌──────────────────────┐
   raw transaction ──────▶│   features.py        │  fit on TRAIN only;
   (API or batch)         │  FeatureEngineer     │  identical code path for
                          └──────────┬───────────┘  training and serving
                                     │              (0 skew across 456 features)
                    ┌────────────────┴────────────────┐
                    ▼                                 ▼
       ┌────────────────────────┐        ┌────────────────────────┐
       │  DETECTOR              │        │  VERIFIER              │
       │  XGBoost (supervised)  │        │  IsolationForest       │
       │  "does this match      │        │  (UNSUPERVISED —       │
       │   known fraud?"        │        │   never sees a label)  │
       │  → fraud probability   │        │  "does this look like  │
       └───────────┬────────────┘        │   anything we normally │
                   │                     │   see?" → anomaly score│
                   │                     └───────────┬────────────┘
                   │   correlation 0.152 — independent by design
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
                    │  additivity verified 1.0e-05  │  + deterministic
                    └───────────────┬───────────────┘    plain-language summary
                                    ▼
                    ┌───────────────────────────────┐
                    │  audit_log.jsonl              │  append-only,
                    │  SHA-256 hash-chained         │  written BEFORE returning
                    └───────────────┬───────────────┘
                                    ▼
                     api.py  ──────────────▶  dashboard/ (Next.js + TS)
                     /score /audit-log            live feed · running totals
                     /metrics /health             · risk evaluation · traces
```

---

## Quickstart

Python 3.10+ and Node 18+. **Runs with no external data download** — a
synthetic IEEE-CIS-shaped generator ships with the repo and `src/config.py`
auto-detects which dataset is present.

```bash
pip install -r requirements.txt
python run_all.py          # data → detector → verifier → explain → pipeline → evaluate
python run_tests.py        # 68 unit tests
```

Then the service and dashboard:

```bash
uvicorn api:app --port 8000
```
```bash
cd dashboard && npm install && npm run dev   # http://localhost:3000
```

### Using the real IEEE-CIS data (what the numbers above come from)

```bash
# accept the rules first: https://www.kaggle.com/c/ieee-fraud-detection/rules
kaggle competitions download -c ieee-fraud-detection -f train_transaction.csv -p data/ieee
kaggle competitions download -c ieee-fraud-detection -f train_identity.csv  -p data/ieee
unzip 'data/ieee/*.zip' -d data/ieee && rm data/ieee/*.zip
python run_all.py
```

Nothing else changes. Config auto-detects `data/ieee`, switches
`AMOUNT_TO_INR` to 85.0, and labels every report with the dataset that produced
it. Column names are Kaggle-compatible throughout and the feature layer selects
columns **by name**, so the 22-V synthetic schema and the 339-V real schema both
work unmodified.

---

## API

| Endpoint | Purpose |
|---|---|
| `POST /score` | Score one transaction → action, both model scores, SHAP explanation |
| `GET /audit-log` | The append-only decision trail (`?limit=`, `?since=`, `?action=`) |
| `GET /audit-log/verify` | Recompute the SHA-256 chain; reports the first broken link |
| `GET /metrics` | Running totals: volume, fraud caught, money saved, escalation rate |
| `GET /health` | Liveness, loaded artefacts, active threshold, dataset in use |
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
│   ├── config.py        paths, costs, thresholds, dataset auto-detection
│   ├── costs.py         the rupee cost model + capacity-constrained sweep
│   ├── features.py      fit-on-train / transform-anywhere feature layer
│   ├── train_detector.py XGBoost, threshold sweep, leakage demo
│   ├── verifier.py      Isolation Forest + agreement gate (+ calibration gate)
│   ├── explain.py       TreeSHAP + deterministic narration
│   ├── pipeline.py      orchestration + hash-chained audit log
│   └── evaluate.py      charts, robustness, FP-cost sensitivity
├── tests/               68 unit tests
├── api.py               FastAPI service
├── dashboard/           Next.js + TypeScript + Framer Motion, live API only
├── outputs/             charts, audit_log.jsonl, evaluation_summary.json
├── PITCH.md             timed 5-minute demo script + defend-live Q&A
└── EVALUATION_METHODOLOGY.md
```

---

## Design decisions, and why

**Why XGBoost over a neural network.** Tabular, heterogeneous, heavily-missing
data is where gradient-boosted trees are strongest. GBTs handle NaN natively
(missingness is signal), retrain in minutes under drift, and — decisively —
**TreeSHAP gives exact, fast per-decision attributions**. Additivity is verified
to 1.0e-05: the explanations provably reconstruct the model's own output. An
approximate attribution over a black box is not good enough when a customer asks
why their payment was declined.

**Why a temporal split.** A random split lets the model train on transactions
that happened *after* the ones it is scored on. Fraud rings persist across
neighbouring transactions, so the model memorises ring identifiers and
recognises the same ring in test. Measured under both strategies with identical
hyperparameters: **a random split inflates PR-AUC from 0.519 to 0.659 — a 26.9%
relative overstatement.** That is the single largest methodological trap in
fraud benchmarking, and it is worth more than any hyperparameter tuning.

**Why a verifier instead of one model.** A single model's 0.5 is
indistinguishable from a 0.5 produced on traffic it has never seen. The two
models fail differently — one knows what past fraud looked like, the other only
knows what normal looks like — and their correlation is 0.152. Disagreement is
never resolved by trusting one of them, because that would make the second model
decorative. It is treated as evidence that automation is outside the region
where it has earned the right to act alone.

**Why cost-weighted instead of F1-optimal.** F1 weights a missed ₹4.4 lakh fraud
and a wrongly-declined ₹200 payment equally. Measured cost of that choice:
**₹3.04 crore**.

**Why a capacity constraint on top of cost.** Unconstrained cost minimisation
flags **56.6%** of real traffic — arithmetically correct, operationally
worthless. The deployed threshold minimises cost subject to a 15% flag budget,
which is how fraud operations actually run. The cap costs ₹38.7 lakh against the
unconstrained optimum and we report that price rather than hiding it.

**What we would do with more time.** A real-time feature store for
cross-transaction velocity (where much of the genuine signal lives, and which
single-transaction scoring cannot see); probability calibration, since
`scale_pos_weight=28.6` deliberately distorts the scores; per-customer friction
cost instead of a flat ₹150; value-weighted review queueing; and score smoothing
near the decision boundary, since 2.43% of decisions currently flip on a 1%
amount change.

**Known limitations** are enumerated honestly — 12 of them, including low
precision by design, a ~25,500-review escalation queue, the boundary-instability
finding, and the gap to the Kaggle leaderboard. See
[EVALUATION_METHODOLOGY.md § Known Limitations](EVALUATION_METHODOLOGY.md#known-limitations).

---

## Testing & CI

```bash
python run_tests.py     # 68 tests
```

Covers the cost model (FN costs the amount, FP costs a flat fee, the sweep finds
the global minimum, the capacity cap is never exceeded), split discipline (an
unseen category must encode to −1; serving and batch paths must agree exactly),
the agreement gate (all four quadrants, and that a disagreement can *never*
produce an autonomous action), audit-log tamper/deletion/reorder/forgery
detection, and the constraint that explanations may only name features present
in the SHAP output.

GitHub Actions runs the tests on Python 3.11/3.12, then executes the entire
documented pipeline end to end from a clean checkout, then smoke-tests the live
API, then typechecks and production-builds the dashboard.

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
  technique. The real IEEE-CIS data is **not vendored** — it must be obtained
  from Kaggle under that competition's own rules.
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
