"""
Step 7: evaluation, charts, and the honest checks.

Produces into outputs/:
  pr_curve.png              precision-recall curve + the deployed operating point
  confusion_matrix.png      at the deployed threshold
  cost_vs_threshold.png     the sweep, with the cost-min and F1-max points marked
  cost_comparison.png       every strategy priced in rupees
  action_buckets.png        fraud rate and volume per gate action
  robustness.png            decision flip rate under tiny input perturbations
  fp_cost_sensitivity.png   how the optimal policy moves with the friction cost
  evaluation_summary.json   every number the README and dashboard quote

The robustness check is included because it is the one that can make the
system look bad, and omitting it would make the rest of the report worth less.
"""
from __future__ import annotations

import json
import os

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.patches as mpatches                              # noqa: E402
import matplotlib.pyplot as plt                                    # noqa: E402
from sklearn.metrics import (average_precision_score,              # noqa: E402
                             precision_recall_curve, roc_auc_score)

from . import config, costs                                        # noqa: E402
from .features import FeatureEngineer, load_raw, temporal_split    # noqa: E402
from .verifier import AUTO_ALLOW, AUTO_BLOCK, ESCALATE, Verifier   # noqa: E402

PALETTE = {
    AUTO_BLOCK: "#d64545",
    ESCALATE: "#e0a020",
    AUTO_ALLOW: "#3d9970",
    "model": "#2b6cb0",
    "baseline": "#8a8a8a",
    "accent": "#6b46c1",
}
plt.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 130, "font.size": 9,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "figure.facecolor": "white",
})


def _save(fig, name: str) -> str:
    path = os.path.join(config.OUTPUTS_DIR, name)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"    -> {name}")
    return path


# --------------------------------------------------------------------- charts
def chart_pr_curve(y, p, threshold, out: dict) -> None:
    prec, rec, thr = precision_recall_curve(y, p)
    ap = average_precision_score(y, p)
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    ax.plot(rec, prec, color=PALETTE["model"], lw=2, label=f"detector (PR-AUC {ap:.3f})")
    ax.axhline(y.mean(), color=PALETTE["baseline"], ls="--", lw=1.2,
               label=f"random ({y.mean():.3f} = fraud rate)")
    b = costs.cost_at_threshold(y, p, out["_amounts"], threshold)
    ax.plot(b.recall, b.precision, "o", ms=9, color=PALETTE["accent"], zorder=5,
            label=f"deployed t={threshold:.3f}\nP={b.precision:.3f} R={b.recall:.3f}")
    ax.set_xlabel("Recall (share of fraud caught)")
    ax.set_ylabel("Precision (share of blocks that are fraud)")
    ax.set_title("Precision-Recall, held-out test set\n(temporal split, latest 30%)")
    ax.legend(loc="upper right", fontsize=7.5)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    _save(fig, "pr_curve.png")


def chart_confusion(b: costs.CostBreakdown, out: dict) -> None:
    m = np.array([[b.true_negatives, b.false_positives],
                  [b.false_negatives, b.true_positives]])
    fig, ax = plt.subplots(figsize=(5.0, 4.2))
    ax.imshow(m, cmap="Blues", norm=matplotlib.colors.LogNorm(vmin=max(m.min(), 1)))
    labels = [["True negative\n(allowed, good)", "FALSE POSITIVE\n(blocked, good)"],
              ["FALSE NEGATIVE\n(allowed, fraud)", "True positive\n(blocked, fraud)"]]
    cost_note = [["Rs 0", f"Rs {b.friction_cost_inr:,.0f}"],
                 [f"Rs {b.fraud_amount_missed_inr:,.0f}", "Rs 0 (loss prevented)"]]
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{labels[i][j]}\n{m[i, j]:,}\n{cost_note[i][j]}",
                    ha="center", va="center", fontsize=8.5,
                    color="white" if m[i, j] > m.max() * 0.4 else "#222")
    ax.set_xticks([0, 1], ["allowed", "blocked"])
    ax.set_yticks([0, 1], ["legitimate", "fraud"])
    ax.set_title(f"Confusion matrix at deployed threshold t={b.threshold:.3f}\n"
                 f"total cost {costs.inr(b.total_cost_inr)}")
    ax.grid(False)
    _save(fig, "confusion_matrix.png")


def chart_cost_vs_threshold(sweep, chosen_t, out: dict) -> None:
    """
    The single most important chart in the project.

    It has to answer two questions at once: why not F1, and why the deployed
    threshold does not sit at the visible cost minimum. The second needs the
    capacity constraint drawn, otherwise the chart looks like we simply missed
    the optimum.
    """
    t = np.array([b.threshold for b in sweep])
    c = np.array([b.total_cost_inr for b in sweep])
    f1 = np.array([b.f1 for b in sweep])
    br = np.array([b.block_rate for b in sweep])
    keep = t <= 1.0
    t, c, f1, br = t[keep], c[keep], f1[keep], br[keep]

    fig, ax = plt.subplots(figsize=(7.0, 4.4))
    ax.plot(t, c / 1e5, color=PALETTE["model"], lw=2, zorder=3, label="total cost")

    # Everything left of here flags more traffic than the review team can take.
    feasible = np.flatnonzero(br <= config.MAX_FLAG_RATE)
    cap_patch = None
    if feasible.size:
        cap_t = float(t[feasible.min()])
        ax.axvspan(t.min(), cap_t, color=PALETTE[AUTO_BLOCK], alpha=0.09, zorder=0)
        # A proxy artist: axvspan's Polygon is not collected by the automatic
        # legend, so the shaded band would otherwise go unexplained. Floating
        # text inside the band is unreadable at this figure size and collides
        # with the legend, which is why this is a legend entry instead.
        cap_patch = mpatches.Patch(
            color=PALETTE[AUTO_BLOCK], alpha=0.25,
            label=f"exceeds review capacity (flags > {config.MAX_FLAG_RATE:.0%})")

    i_cost = int(np.argmin(c))
    ax.plot(t[i_cost], c[i_cost] / 1e5, "v", ms=9, color=PALETTE["baseline"], zorder=4,
            label=f"unconstrained optimum t={t[i_cost]:.3f} "
                  f"(flags {br[i_cost]:.0%} - unstaffable)")

    b_dep = costs.cost_at_threshold(out["_y"], out["_p"], out["_amounts"], chosen_t)
    ax.axvline(chosen_t, color=PALETTE["accent"], lw=2, zorder=4,
               label=f"DEPLOYED t={chosen_t:.3f} -> {costs.inr(b_dep.total_cost_inr)} "
                     f"(flags {b_dep.block_rate:.0%})")

    i_f1 = int(np.argmax(f1))
    ax.axvline(t[i_f1], color=PALETTE[AUTO_BLOCK], ls="--", lw=1.6, zorder=4,
               label=f"F1-optimal t={t[i_f1]:.3f} -> {costs.inr(c[i_f1])}")

    ax.set_xlabel("Decision threshold")
    ax.set_ylabel("Total cost (Rs lakh)")
    ax.set_title("Why cost, not F1 - and why the deployed threshold is not the minimum")
    handles, labels = ax.get_legend_handles_labels()
    if cap_patch is not None:
        handles.append(cap_patch)
        labels.append(cap_patch.get_label())
    ax.legend(handles, labels, fontsize=7, loc="upper left")
    _save(fig, "cost_vs_threshold.png")


def chart_cost_comparison(rows: list[tuple[str, float, str]], out: dict) -> None:
    names = [r[0] for r in rows]
    vals = [r[1] / 1e5 for r in rows]
    cols = [r[2] for r in rows]
    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    bars = ax.barh(names, vals, color=cols)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_width() * 1.01, bar.get_y() + bar.get_height() / 2,
                f"Rs {v:,.2f}L", va="center", fontsize=8)
    ax.set_xlabel("Total cost on held-out test set (Rs lakh, lower is better)")
    ax.set_title("Cost of each strategy - the only comparison that matters")
    ax.invert_yaxis()
    ax.set_xlim(0, max(vals) * 1.22)
    _save(fig, "cost_comparison.png")


def chart_action_buckets(actions, y, amounts, out: dict) -> None:
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.4, 3.9))
    order = [AUTO_BLOCK, ESCALATE, AUTO_ALLOW]
    rates = [float(y[actions == a].mean()) * 100 if (actions == a).sum() else 0 for a in order]
    shares = [float((actions == a).mean()) * 100 for a in order]
    cols = [PALETTE[a] for a in order]
    lbl = [a.replace("_", "\n") for a in order]

    a1.bar(lbl, rates, color=cols)
    a1.axhline(y.mean() * 100, color="#444", ls="--", lw=1.2,
               label=f"overall {y.mean() * 100:.2f}%")
    for i, v in enumerate(rates):
        a1.text(i, v * 1.03, f"{v:.2f}%", ha="center", fontsize=8.5)
    a1.set_ylabel("Fraud rate within bucket (%)")
    a1.set_title("Fraud rate per action")
    a1.legend(fontsize=7.5)

    a2.bar(lbl, shares, color=cols)
    for i, v in enumerate(shares):
        a2.text(i, v * 1.02, f"{v:.1f}%", ha="center", fontsize=8.5)
    a2.set_ylabel("Share of traffic (%)")
    a2.set_title("Traffic routed to each action")
    fig.suptitle("Agreement gate: what each bucket contains", fontsize=10)
    _save(fig, "action_buckets.png")


def chart_robustness(res: dict, out: dict) -> None:
    pct = [r["perturbation_pct"] for r in res["sweep"]]
    binf = [r["binary_flip_rate"] * 100 for r in res["sweep"]]
    actf = [r["action_flip_rate"] * 100 for r in res["sweep"]]
    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    ax.plot(pct, binf, "o-", color=PALETTE["model"], label="block/allow decision flips")
    ax.plot(pct, actf, "s-", color=PALETTE[ESCALATE], label="3-way action flips")
    ax.set_xlabel("Perturbation applied to TransactionAmt (%)")
    ax.set_ylabel("Decisions that changed (%)")
    ax.set_title("Robustness: how often a tiny amount change flips the decision")
    ax.legend(fontsize=8)
    _save(fig, "robustness.png")


def chart_fp_sensitivity(rows: list[dict], out: dict) -> None:
    fp = [r["fp_cost"] for r in rows]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.6, 3.9))
    a1.plot(fp, [r["threshold"] for r in rows], "o-", color=PALETTE["model"])
    a1.set_xlabel("Assumed false-positive cost (Rs)")
    a1.set_ylabel("Cost-optimal threshold")
    a1.set_title("Threshold moves with the friction cost")
    a1.axvline(config.FALSE_POSITIVE_COST_INR, color=PALETTE["accent"], ls="--", lw=1.4,
               label=f"assumed Rs {config.FALSE_POSITIVE_COST_INR:.0f}")
    a1.legend(fontsize=7.5)

    a2.plot(fp, [r["block_rate"] * 100 for r in rows], "o-", color=PALETTE[AUTO_BLOCK],
            label="block rate")
    a2.plot(fp, [r["recall"] * 100 for r in rows], "s-", color=PALETTE[AUTO_ALLOW],
            label="recall")
    a2.set_xlabel("Assumed false-positive cost (Rs)")
    a2.set_ylabel("%")
    a2.set_title("Policy aggressiveness vs friction cost")
    a2.legend(fontsize=7.5)
    fig.suptitle("Sensitivity to the one number we assumed", fontsize=10)
    _save(fig, "fp_cost_sensitivity.png")


# ---------------------------------------------------------------- robustness
def robustness_check(model, ver: Verifier, fe: FeatureEngineer, test_df: pd.DataFrame,
                     threshold: float, n_sample: int = 4000,
                     pcts=(0.5, 1.0, 2.0, 5.0)) -> dict:
    """
    Perturb TransactionAmt by a trivial amount and count decision flips.

    A transaction whose block/allow outcome changes when the amount moves by 1%
    was never firmly decided. A high flip rate is a genuine weakness - it means
    customers near the boundary get inconsistent treatment for reasons they
    cannot perceive - so it is measured and reported rather than omitted.
    """
    rng = np.random.default_rng(config.RANDOM_SEED)
    idx = rng.choice(len(test_df), size=min(n_sample, len(test_df)), replace=False)
    base_df = test_df.iloc[idx].reset_index(drop=True)

    X0 = fe.transform(base_df)
    p0 = model.predict_proba(X0)[:, 1]
    a0 = np.array([d.action for d in ver.decide(p0, fe.fill_for_sklearn(X0))])
    b0 = p0 >= threshold

    sweep = []
    for pct in pcts:
        # Symmetric: half nudged up, half down, so this is not a directional test.
        sign = rng.choice([-1.0, 1.0], size=len(base_df))
        pert = base_df.copy()
        pert["TransactionAmt"] = pert["TransactionAmt"] * (1.0 + sign * pct / 100.0)
        X1 = fe.transform(pert)
        p1 = model.predict_proba(X1)[:, 1]
        a1 = np.array([d.action for d in ver.decide(p1, fe.fill_for_sklearn(X1))])
        b1 = p1 >= threshold
        sweep.append({
            "perturbation_pct": pct,
            "binary_flip_rate": float((b0 != b1).mean()),
            "action_flip_rate": float((a0 != a1).mean()),
            "mean_abs_score_change": float(np.abs(p1 - p0).mean()),
            "max_abs_score_change": float(np.abs(p1 - p0).max()),
        })
    return {"n_sample": int(len(base_df)), "sweep": sweep}


def fp_cost_sensitivity(y, p, amounts, fp_costs=(25, 50, 100, 150, 300, 600, 1200)) -> list[dict]:
    rows = []
    for fp in fp_costs:
        best = costs.best_by_cost(costs.sweep_thresholds(y, p, amounts, 200, fp_cost=float(fp)))
        rows.append({"fp_cost": float(fp), "threshold": best.threshold,
                     "block_rate": best.block_rate, "recall": best.recall,
                     "precision": best.precision, "total_cost_inr": best.total_cost_inr})
    return rows


# --------------------------------------------------------------------- main
def main() -> None:
    config.ensure_dirs()
    print("=" * 74)
    print("STEP 7  EVALUATION  |  charts, robustness, sensitivity")
    print("=" * 74)

    report = json.load(open(config.DETECTOR_REPORT_PATH))
    ver_report = json.load(open(config.VERIFIER_REPORT_PATH))
    threshold = report["threshold"]["deployed"]

    model = joblib.load(config.DETECTOR_PATH)
    fe: FeatureEngineer = joblib.load(config.FEATURES_PATH)
    ver: Verifier = joblib.load(config.VERIFIER_PATH)

    df = load_raw()
    train_df, test_df, _ = temporal_split(df)
    scores = pd.read_csv(f"{config.MODELS_DIR}/test_scores.csv")
    y = scores["isFraud"].to_numpy()
    p = scores["detector_score"].to_numpy()
    amounts = scores["amount_inr"].to_numpy()
    actions = scores["action"].to_numpy()
    out = {"_amounts": amounts, "_y": y, "_p": p}

    deployed = costs.cost_at_threshold(y, p, amounts, threshold)
    sweep = costs.sweep_thresholds(y, p, amounts)
    cutoff = report["baselines"]["naive_amount_p95"]["amount_cutoff_inr"]
    baseline = costs.naive_amount_baseline(y, amounts, cutoff)
    nothing = costs.do_nothing_cost(y, amounts)
    block_all = costs.block_everything_cost(y, amounts)
    f1_pick = costs.best_by_f1(sweep)

    print("\n  charts:")
    chart_pr_curve(y, p, threshold, out)
    chart_confusion(deployed, out)
    chart_cost_vs_threshold(sweep, threshold, out)
    chart_cost_comparison([
        ("Approve everything", nothing, PALETTE["baseline"]),
        ("Block everything", block_all, PALETTE["baseline"]),
        ("Naive baseline (amt > p95)", baseline.total_cost_inr, PALETTE[AUTO_BLOCK]),
        ("Detector @ F1-optimal", f1_pick.total_cost_inr, PALETTE[ESCALATE]),
        ("Detector @ cost-optimal", deployed.total_cost_inr, PALETTE["model"]),
    ], out)
    chart_action_buckets(actions, y, amounts, out)

    print("\n  robustness check (perturbing TransactionAmt):")
    rob = robustness_check(model, ver, fe, test_df, threshold)
    chart_robustness(rob, out)
    for r in rob["sweep"]:
        print(f"    +/-{r['perturbation_pct']:>4.1f}% amount -> "
              f"{r['binary_flip_rate']:>6.2%} of block/allow decisions flip, "
              f"{r['action_flip_rate']:>6.2%} of 3-way actions flip "
              f"(mean |dscore| {r['mean_abs_score_change']:.4f})")
    one_pct = next(r for r in rob["sweep"] if r["perturbation_pct"] == 1.0)
    print(f"\n    HONEST READING: at a 1% amount change, "
          f"{one_pct['binary_flip_rate']:.2%} of block/allow decisions flip.")
    if one_pct["binary_flip_rate"] > 0.02:
        print("    That is material. These are borderline transactions where the score")
        print("    sits within noise of the threshold. This is a real weakness and is")
        print("    listed under Known Limitations, not buried.")
    else:
        print("    That is low, but it is not zero - some transactions do sit on the")
        print("    boundary, and they are exactly the ones the escalation band exists for.")

    print("\n  false-positive cost sensitivity:")
    fps = fp_cost_sensitivity(y, p, amounts)
    chart_fp_sensitivity(fps, out)
    for r in fps:
        print(f"    FP cost Rs {r['fp_cost']:>6.0f} -> t={r['threshold']:.3f}  "
              f"block {r['block_rate']:>6.2%}  recall {r['recall']:>6.2%}")

    # ------------------------------------------------------------- summary
    leak_path = os.path.join(config.OUTPUTS_DIR, "leakage_demo.json")
    leakage = json.load(open(leak_path)) if os.path.exists(leak_path) else None

    summary = {
        "dataset": {
            "name": config.DATASET_NAME,
            # Repo-relative: an absolute path bakes the developer's home
            # directory (and username) into a file that ships publicly.
            "source": os.path.relpath(config.DATA_DIR, config.ROOT).replace("\\", "/"),
            "amount_to_inr": config.AMOUNT_TO_INR,
            "n_total": int(len(df)), "n_train": int(len(train_df)), "n_test": int(len(test_df)),
            "test_fraud_rate": float(y.mean()),
            "test_fraud_exposure_inr": float(amounts[y == 1].sum()),
        },
        "split": report["split"],
        "cost_model": {
            "false_negative": "full transaction amount",
            "false_positive_inr": config.FALSE_POSITIVE_COST_INR,
        },
        "detector": {
            "roc_auc": report["test_metrics"]["roc_auc"],
            "pr_auc": report["test_metrics"]["pr_auc"],
            "threshold": threshold,
            "precision": deployed.precision, "recall": deployed.recall, "f1": deployed.f1,
            "block_rate": deployed.block_rate,
            "total_cost_inr": deployed.total_cost_inr,
        },
        "comparison_inr": {
            "approve_everything": nothing,
            "block_everything": block_all,
            "naive_p95_baseline": baseline.total_cost_inr,
            "detector_f1_optimal": f1_pick.total_cost_inr,
            "detector_cost_optimal": deployed.total_cost_inr,
            "savings_vs_baseline": baseline.total_cost_inr - deployed.total_cost_inr,
            "savings_vs_baseline_pct": 100 * (baseline.total_cost_inr - deployed.total_cost_inr)
                                       / baseline.total_cost_inr,
            "f1_choice_would_cost_extra": f1_pick.total_cost_inr - deployed.total_cost_inr,
        },
        "verifier_gate": ver_report,
        "robustness": rob,
        "fp_cost_sensitivity": fps,
        "leakage_demo": leakage,
    }
    path = os.path.join(config.OUTPUTS_DIR, "evaluation_summary.json")
    with open(path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n  saved: {path}")
    print(f"  charts written to {config.OUTPUTS_DIR}")


if __name__ == "__main__":
    main()
