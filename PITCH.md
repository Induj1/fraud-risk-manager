# 5-Minute Pitch — Shot List & Script

Timings follow the brief: problem 30s → architecture 90s → live demo 120s →
metrics 60s. Total 5:00, with ~15s of slack built in.

Every number below is in `outputs/evaluation_summary.json`. **Re-read them off
the file before recording** — if you rerun on real IEEE-CIS data they will
change, and quoting stale figures is the one mistake that would undo the
credibility this project is built on.

**Setup before you hit record**

```bash
uvicorn api:app --port 8000        # terminal 1
cd dashboard && npm run dev        # terminal 2
```

Open `http://localhost:3000`. Have the **Overview** tab showing, and a second
browser tab already on **Models**. Pre-fill the risk form with the disposable-email
transaction (it's the default). Close every other window.

---

## 0:00 – 0:30 · The problem

> "A payments company loses money three ways: fraud it fails to stop, good
> customers it wrongly blocks, and analysts it burns reviewing the wrong
> queue. Most fraud models optimise accuracy or F1 — and on a dataset that's
> 96% legitimate, a model that approves everything scores 96% accuracy and
> loses every rupee.
>
> So I didn't build a classifier. I built a risk manager that decides in
> rupees, explains every decision, and refuses to act alone when it isn't
> sure."

*On screen: the dashboard Overview, live feed already streaming.*

---

## 0:30 – 2:00 · Architecture

> "Two models, deliberately trained on different information.
>
> The **detector** is XGBoost, supervised. It knows what past fraud looked
> like. The **verifier** is an Isolation Forest that never sees a single fraud
> label — it only knows what normal traffic looks like. Their score
> correlation is 0.34, and that independence is the entire point.
>
> They gate each other. Both say high risk, we auto-block. Both say low risk,
> we auto-allow. **If they disagree, no autonomous action happens at all** — it
> goes to a human. I never resolve a disagreement by picking the model I like
> better, because that would make the second model decorative.
>
> Why that matters: the detector alone, at its cost-optimal threshold, would
> auto-block **19.5% of all traffic**. No payments business can ship that. The
> agreement gate brings it down to **2.7%**, and in doing so it spared **5,221
> legitimate customers** a wrong automated decline — without letting a single
> fraudulent transaction through, because escalations are held, not allowed.
>
> Every decision gets a SHAP attribution that provably reconstructs the model's
> own output — I verify additivity to 4×10⁻⁶ — and is written to a SHA-256
> hash-chained append-only log before the response is returned."

*On screen: click through to **Rules** to show the agreement-gate truth table,
then back to Overview.*

---

## 2:00 – 4:00 · Live demo

**Beat 1 — the escalation (this is the money shot).**

Click **Run risk analysis** on the pre-filled transaction.

> "₹12,500, disposable email domain, four-day-old account, mobile device
> that's been seen before in a fraud ring.
>
> The detector scores it 0.98 — it's very confident this is fraud. But the
> verifier looks at the *structure* of the transaction and says it's ordinary.
> They disagree. So the system does not block it. It escalates.
>
> This is the case that matters. A single-model system blocks here and is
> sometimes wrong about a real customer. Across the held-out set this exact
> pattern happened **5,221 times**."

**Beat 2 — explainability.**

Point at the SHAP bars.

> "And the analyst isn't told 'the model said so'. These are the three factors
> that actually drove the score, with direction and weight, straight from
> TreeSHAP. Note it says the top three account for only 17% of the evidence —
> the model is combining many weak signals, and the interface says so rather
> than pretending three features explain everything."

**Beat 3 — auditability.**

Click **Decision trace**.

> "Every decision has a full trace: received, features built, detector scored,
> verifier scored, decision gated, action logged — with measured per-stage
> timings, not illustrative ones. And each record commits to the hash of the
> one before it, so editing any past decision breaks every hash after it."

Click **Audit Logs** in the nav → **Re-verify**.

> "That's the whole chain recomputed live. Six thousand records, unmodified."

---

## 4:00 – 5:00 · Metrics and cost

Switch to the **Models** tab, scroll to `cost_vs_threshold.png`.

> "Here's the finding I'd most like to be asked about.
>
> The blue curve is total cost in rupees against decision threshold. The red
> line is where F1 is maximised. The purple line is where cost is minimised.
> **They are nowhere near each other.**
>
> Tuning this model for F1 would have scored 0.48 — nearly double the F1 of the
> threshold I actually shipped — and cost **₹32.1 lakh more. 2.9× the total
> loss.** F1 treats a missed ₹80,000 fraud and a wrongly-declined ₹200 payment
> as the same error. The business does not.
>
> Against the naive baseline everyone reaches for — block anything above the
> 95th percentile amount — this saves **₹24.6 lakh, 58.7% cheaper**, on a
> held-out set split by *time*, never randomly. I measured that too: a random
> split inflates PR-AUC by 6.2% because fraud rings persist across neighbouring
> transactions and the model just memorises them.
>
> And it's all in the repo, including eleven known limitations — the precision
> is 0.165 by design, the 19% escalation rate is a real staffing cost, and the
> verifier only caught 13 frauds the detector missed. I'd rather show you those
> numbers than have you find them."

---

## Likely questions — one-line answers

| Question | Answer |
|---|---|
| Why XGBoost, not a neural net? | Tabular, heavily-missing data is GBT territory; native NaN handling; retrains in seconds under drift; and TreeSHAP gives *exact* attributions. I have to explain every block to a customer. |
| Why a temporal split? | A random split trains on transactions that happened after the ones it's scored on. Measured: PR-AUC inflates 0.495→0.526. |
| Why a verifier, not one tuned model? | One model's 0.5 is indistinguishable from a 0.5 on traffic it's never seen. The two fail differently — correlation 0.34. |
| Why cost, not F1? | Measured: ₹32.1 lakh. |
| Your precision is 0.165 — isn't that bad? | It's the cost optimum given FN = full amount and FP = ₹150. The gate absorbs most of it into review rather than customer-facing declines. Raise the assumed friction cost and the threshold moves — there's a sensitivity chart for exactly that. |
| Is this synthetic data? | *(Answer honestly with whatever you actually ran.)* The generator produces realistic shape with genuine Bayes error — my first version scored ROC-AUC 1.0000 and I rebuilt it because a too-easy benchmark is worse than none. Swapping to real IEEE-CIS is one config line. |
| What would you do next? | Real-time feature store for cross-transaction velocity, probability calibration, per-customer friction cost, and scheduled retraining — the fraud rate already drifts 3.2%→3.9% inside one six-month window. |

---

## Recording notes

- 1440×900 browser window, dashboard zoomed to 100%.
- Do a dry run first: the very first `/score` call after server start is slow
  (model warm-up) — fire one throwaway request before recording.
- Don't narrate the UI ("now I'm clicking..."). Narrate the *decision*.
- If you only have time to land one point, land the cost-vs-F1 chart.
