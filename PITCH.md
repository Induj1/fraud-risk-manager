# 5-Minute Pitch — Shot List & Script

Timings follow the brief: problem 30s → architecture 90s → live demo 120s →
metrics 60s. Total 5:00, with ~15s of slack.

Every number below is in `outputs/evaluation_summary.json`. **Re-read them off
the file before recording** — if you retrain, they change, and quoting stale
figures is the one mistake that would undo the credibility this project is
built on.

## Setup before you hit record

```bash
uvicorn api:app --port 8000        # terminal 1
cd dashboard && npm run dev        # terminal 2
```

Open `http://localhost:3000` at ~1440×900. Have **Overview** showing and a
second tab already on **Models**. Close everything else.

**Do a dry run first.** Click **Load risky example**, wait until the caption
reads *"Scoring a real held-out risky transaction with all 456 features"*, then
**Run risk analysis**. Two reasons:

1. The first score after a server start is slow (model warm-up).
2. **Do not score the default form values on camera.** Composing from scratch
   sends only the nine visible fields — a genuinely sparse transaction, which
   usually returns ALLOW. The demo needs the loaded example.

---

## 0:00 – 0:30 · The problem

> "A payments company loses money three ways: fraud it fails to stop, good
> customers it wrongly blocks, and analysts it burns reviewing the wrong queue.
>
> Most fraud models optimise accuracy or F1. On this dataset — 96.5%
> legitimate — a model that approves everything scores 96.5% accuracy and
> loses **₹8.2 crore**.
>
> So I didn't build a classifier. I built a risk manager that decides in
> rupees, explains every decision, and refuses to act alone when it isn't sure."

*On screen: the dashboard Overview, live feed streaming.*

---

## 0:30 – 2:00 · Architecture

> "Two models, deliberately trained on different information.
>
> The **detector** is XGBoost, supervised — it knows what past fraud looked
> like. The **verifier** is an Isolation Forest that never sees a single fraud
> label — it only knows what normal traffic looks like. Their score correlation
> is **0.15**, and that independence is the entire point.
>
> They gate each other. Both high risk → auto-block. Both low → auto-allow.
> **If they disagree, no autonomous action happens at all** — it goes to a
> human. I never resolve a disagreement by picking the model I like better,
> because that would make the second model decorative.
>
> Why that matters: the detector alone, at its deployed threshold, would
> auto-block **12.5% of all traffic**. The agreement gate brings that to
> **1.5%**, and in doing so spared **16,763 legitimate customers** a wrong
> automated decline — without letting one fraudulent transaction through,
> because escalations are held, not allowed.
>
> And before I capped it, pure cost minimisation wanted to flag **57%** of the
> book. Correct arithmetic, unstaffable policy. So the deployed threshold
> minimises cost *subject to a review-capacity budget* — which is how fraud
> teams actually run.
>
> Every decision gets a SHAP attribution verified to reconstruct the model's own
> output to one part in a hundred thousand, and is written to a SHA-256
> hash-chained append-only log before the response returns."

*Click through to **Rules** to show the gate truth table, then back.*

---

## 2:00 – 4:00 · Live demo

**Beat 1 — a real block.**

Click **Load risky example** → **Run risk analysis**.

> "A real held-out transaction, scored on all 456 features — not something I
> typed in.
>
> The detector scores it 0.997. The verifier independently finds it
> structurally anomalous. They agree, so it's blocked automatically — and the
> whole decision took about half a second."

**Beat 2 — the escalation (the money shot).**

Filter the live feed to **Review**, click any row.

> "Now the case that actually matters. Here the detector says high risk, and the
> verifier says this looks structurally ordinary. They disagree — so the system
> does **not** block. It escalates to a human.
>
> A single-model system blocks here and is sometimes wrong about a real
> customer. Across the held-out set that pattern happened **16,763 times**."

**Beat 3 — explainability.**

Point at the SHAP bars.

> "The analyst isn't told 'the model said so'. These are the three factors that
> actually drove the score, with direction and weight, straight from TreeSHAP.
> And it reports what share of the evidence those three account for — the model
> combines many weak signals, and the interface says so rather than pretending
> three features explain everything."

**Beat 4 — auditability.**

Click **Decision trace**.

> "Received, features built, detector scored, verifier scored, decision gated,
> action logged — with **measured** per-stage timings. The pipeline records them
> with a perf counter, because an explainability surface that invents its own
> timestamps is worse than none. And each record commits to the hash of the one
> before it, so editing any past decision breaks every hash after it."

Click **Audit Logs** → **Re-verify**.

> "That's the whole chain recomputed live. Every record, unmodified."

---

## 4:00 – 5:00 · Metrics and cost

Switch to **Models**, scroll to `cost_vs_threshold.png`.

> "The finding I'd most like to be asked about.
>
> Blue is total cost in rupees against decision threshold. Red is where F1 is
> maximised. Purple is where cost is minimised. **They are nowhere near each
> other.**
>
> Tuning for F1 would have scored 0.49 — 60% higher F1 than what I shipped —
> and cost **₹3.04 crore more. 2.1× the total loss.** F1 treats a missed
> ₹4.4 lakh fraud and a wrongly-declined ₹200 payment as the same error. The
> business does not.
>
> Against the naive baseline everyone reaches for — block anything above the
> 95th percentile amount — this saves **₹1.83 crore, 40.6% cheaper**, on 590,540
> real IEEE-CIS transactions split by *time*, never randomly. I measured that
> too: a random split would have let me claim PR-AUC 0.66 instead of 0.52. A
> **27% overstatement**, purely from the evaluation protocol.
>
> It's all in the repo, including twelve known limitations — precision is 0.20
> by design, the 14% escalation rate is roughly 25,000 reviews, and 2.4% of
> decisions flip if you change the amount by 1%. That last one is a real
> fairness problem and the first thing I'd fix. I'd rather show you those
> numbers than have you find them."

---

## Likely questions — one-line answers

| Question | Answer |
|---|---|
| Why XGBoost, not a neural net? | Tabular, heavily-missing data is GBT territory; native NaN handling; retrains in minutes under drift; and TreeSHAP gives *exact* attributions. I have to explain every block to a customer. |
| Why a temporal split? | A random split trains on transactions that happened after the ones it's scored on. Measured on real data: PR-AUC inflates 0.519 → 0.659, a 27% overstatement. |
| Why a verifier, not one tuned model? | One model's 0.5 is indistinguishable from a 0.5 on traffic it has never seen. The two fail differently — correlation 0.15. |
| Why cost, not F1? | Measured: ₹3.04 crore. |
| Why cap the flag rate at all? | Unconstrained cost minimisation flagged 57% of traffic. Arithmetically right, operationally worthless. The cap costs ₹38.7 lakh and I report that price. |
| Precision 0.196 — isn't that bad? | It's the cost optimum given FN = full amount, FP = ₹150, under a 15% capacity cap. The gate absorbs most of it into review rather than customer-facing declines. The FP-sensitivity chart shows that at ₹600 friction the unconstrained optimum lands almost exactly where the cap put us — two routes to the same operating point. |
| ROC-AUC 0.885 — winners hit 0.945? | They used heavy per-entity aggregation, UID reconstruction and large ensembles. This is one model with a general-purpose feature layer, optimised for explainability and retraining speed. A deliberate trade, and a real gap. |
| Is this real data? | Yes — the full IEEE-CIS dataset, 590,540 transactions. A synthetic generator also ships so the repo runs on a clean clone with no Kaggle account; config auto-detects which is present and every report records its source. |
| What would you do next? | A real-time feature store for cross-transaction velocity, probability calibration, per-customer friction cost instead of a flat ₹150, value-weighted review queueing, and score smoothing near the boundary. |

---

## If you only land one point

The cost-vs-F1 chart. Everything else supports it.

## Recording notes

- Narrate the *decision*, not the UI. Never say "now I'm clicking…".
- Don't rush the escalation beat — it's the one thing most submissions won't have.
- If a number on screen differs from your script, read the screen. Always.
