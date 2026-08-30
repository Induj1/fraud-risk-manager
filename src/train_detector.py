"""
Step 3: train the supervised detector (XGBoost) and pick its decision
threshold by MINIMISING RUPEE COST, not F1.

Why gradient-boosted trees and not a neural net:
  - tabular, heterogeneous, heavily-missing data is exactly what GBTs are
    best at; a NN needs far more preprocessing to match them here
  - native NaN handling (missingness is itself a fraud signal)
  - fast to retrain, which matters when fraud patterns drift weekly
  - and the decisive one: TreeSHAP gives exact, fast per-decision
    attributions. We have to explain every autonomous block. An
    approximate attribution over a black-box net is not good enough when a
    customer asks why their payment was declined.

Split discipline:
  - TEST  = latest 30% by timestamp, touched exactly once, for reporting.
  - VALID = latest 15% OF TRAIN by timestamp, used for early stopping AND for
    choosing the decision threshold.

The deployed threshold is chosen on VALIDATION, not on test. Sweeping the
threshold on the test set and then reporting the resulting cost would be
fitting a parameter on the held-out data. We report the test-optimal
("oracle") threshold too, purely to show how much was left on the table -
it is explicitly NOT the deployed value.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from xgboost import XGBClassifier

from . import config, costs
from .features import FeatureEngineer, load_raw, temporal_split


def build_model(scale_pos_weight: float, seed: int = config.RANDOM_SEED) -> XGBClassifier:
    return XGBClassifier(
        n_estimators=2000,
        learning_rate=0.05,
        max_depth=6,
        min_child_weight=3,
        subsample=0.9,
        colsample_bytree=0.8,
        reg_lambda=1.5,
        reg_alpha=0.1,
        gamma=0.1,
        objective="binary:logistic",
        eval_metric="aucpr",           # PR-AUC, not accuracy: the classes are 96.5/3.5
        tree_method="hist",
        scale_pos_weight=scale_pos_weight,
        early_stopping_rounds=100,
        random_state=seed,
        n_jobs=-1,
    )


def train(train_fraction: float = config.TRAIN_FRACTION, quiet: bool = False) -> dict:
    config.ensure_dirs()
    t0 = time.time()

    print("=" * 74)
    print("STEP 3  DETECTOR  |  XGBoost + cost-minimising threshold")
    print("=" * 74)

    df = load_raw()
    train_df, test_df, split_dt = temporal_split(df, train_fraction)

    print(f"  dataset            : {config.DATASET_NAME} | {len(df):,} transactions")
    print(f"                       {config.DATA_DIR}")
    print(f"  SPLIT              : TEMPORAL (never random) at TransactionDT={split_dt:,}")
    print(f"    train            : {len(train_df):,} rows | fraud {train_df.isFraud.mean():.3%}")
    print(f"    test  (held out) : {len(test_df):,} rows | fraud {test_df.isFraud.mean():.3%}")

    # -------------------------------------------- inner temporal validation
    inner_cut = int(len(train_df) * 0.85)
    fit_df = train_df.iloc[:inner_cut]
    val_df = train_df.iloc[inner_cut:]
    print(f"    valid (in-train) : {len(val_df):,} rows | fraud {val_df.isFraud.mean():.3%}"
          " (latest 15% of train)")

    # Encoders are fitted on the FIT slice only - the validation slice is used
    # to choose a threshold, so it must stay unseen by the encoders too.
    fe = FeatureEngineer().fit(fit_df)
    X_fit, y_fit = fe.transform(fit_df), fit_df["isFraud"].to_numpy()
    X_val, y_val = fe.transform(val_df), val_df["isFraud"].to_numpy()
    X_test, y_test = fe.transform(test_df), test_df["isFraud"].to_numpy()
    print(f"  features           : {X_fit.shape[1]}")

    pos = max(int(y_fit.sum()), 1)
    spw = (len(y_fit) - pos) / pos
    model = build_model(scale_pos_weight=spw)
    model.fit(X_fit, y_fit, eval_set=[(X_val, y_val)], verbose=False)
    print(f"  trained            : {model.best_iteration + 1} trees "
          f"(early-stopped, scale_pos_weight={spw:.1f})")

    p_val = model.predict_proba(X_val)[:, 1]
    p_test = model.predict_proba(X_test)[:, 1]

    amt_val = (val_df["TransactionAmt"].to_numpy(dtype=float) * config.AMOUNT_TO_INR)
    amt_test = (test_df["TransactionAmt"].to_numpy(dtype=float) * config.AMOUNT_TO_INR)

    # ------------------------------------------------------ ranking quality
    roc = roc_auc_score(y_test, p_test)
    pr_auc = average_precision_score(y_test, p_test)
    print(f"\n  ranking (test)     : ROC-AUC {roc:.4f} | PR-AUC {pr_auc:.4f} "
          f"(baseline PR-AUC = fraud rate = {y_test.mean():.4f})")

    # --------------------------------------------- threshold sweep on VALID
    val_sweep = costs.sweep_thresholds(y_val, p_val, amt_val)
    unconstrained = costs.best_by_cost(val_sweep)
    chosen = costs.best_by_cost_within_capacity(val_sweep, config.MAX_FLAG_RATE)
    f1_pick_val = costs.best_by_f1(val_sweep)
    threshold = chosen.threshold

    print(f"\n  THRESHOLD SWEEP (on validation, {len(val_sweep)} thresholds)")
    print(f"    cost-optimal, unconstrained : t={unconstrained.threshold:.4f}  "
          f"cost {costs.inr(unconstrained.total_cost_inr)}  "
          f"flags {unconstrained.block_rate:.1%} of traffic")
    print(f"    F1-optimal                  : t={f1_pick_val.threshold:.4f}  "
          f"cost {costs.inr(f1_pick_val.total_cost_inr)}  "
          f"flags {f1_pick_val.block_rate:.1%}")
    print(f"    DEPLOYED, capacity-capped   : t={threshold:.4f}  "
          f"cost {costs.inr(chosen.total_cost_inr)}  "
          f"flags {chosen.block_rate:.1%}  (cap {config.MAX_FLAG_RATE:.0%})")
    print(f"      P={chosen.precision:.3f} R={chosen.recall:.3f}")
    print(f"    -> Choosing by F1 would cost "
          f"{costs.inr(f1_pick_val.total_cost_inr - chosen.total_cost_inr)} more.")
    print(f"    -> The capacity cap costs "
          f"{costs.inr(chosen.total_cost_inr - unconstrained.total_cost_inr)} versus the "
          f"unconstrained")
    print(f"       optimum, which would flag {unconstrained.block_rate:.0%} of traffic "
          f"and is unstaffable.")

    # ------------------------------------------- apply that threshold to TEST
    test_at_chosen = costs.cost_at_threshold(y_test, p_test, amt_test, threshold)
    test_sweep = costs.sweep_thresholds(y_test, p_test, amt_test)
    oracle = costs.best_by_cost(test_sweep)          # reported, never deployed
    f1_pick_test = costs.best_by_f1(test_sweep)

    # ------------------------------------------------------------ baselines
    cutoff = float(np.quantile(train_df["TransactionAmt"].to_numpy(dtype=float)
                               * config.AMOUNT_TO_INR, config.BASELINE_AMOUNT_QUANTILE))
    baseline = costs.naive_amount_baseline(y_test, amt_test, cutoff)
    nothing = costs.do_nothing_cost(y_test, amt_test)
    block_all = costs.block_everything_cost(y_test, amt_test)

    savings = baseline.total_cost_inr - test_at_chosen.total_cost_inr
    savings_pct = 100.0 * savings / baseline.total_cost_inr if baseline.total_cost_inr else 0.0

    print("\n" + "-" * 74)
    print("  HELD-OUT TEST RESULTS  (threshold chosen on validation, not here)")
    print("-" * 74)
    hdr = f"  {'strategy':<34}{'precision':>10}{'recall':>9}{'F1':>7}{'total cost':>18}"
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))

    def row(name, b):
        print(f"  {name:<34}{b.precision:>10.3f}{b.recall:>9.3f}{b.f1:>7.3f}"
              f"{costs.inr(b.total_cost_inr):>18}")

    print(f"  {'approve everything':<34}{'-':>10}{0.0:>9.3f}{'-':>7}{costs.inr(nothing):>18}")
    print(f"  {'block everything':<34}{'-':>10}{1.0:>9.3f}{'-':>7}{costs.inr(block_all):>18}")
    row(f"NAIVE BASELINE (amt > p95)", baseline)
    row("detector @ F1-optimal (test)", f1_pick_test)
    row("DETECTOR @ capacity-capped [DEPLOYED]", test_at_chosen)
    row("detector @ oracle threshold", oracle)

    print(f"\n  cost-optimal threshold t = {threshold:.4f}")
    print(f"  fraud caught      : {test_at_chosen.true_positives}/"
          f"{test_at_chosen.true_positives + test_at_chosen.false_negatives}"
          f"  ({costs.inr(test_at_chosen.fraud_amount_caught_inr)} recovered)")
    print(f"  fraud missed      : {costs.inr(test_at_chosen.fraud_amount_missed_inr)}")
    print(f"  friction cost     : {costs.inr(test_at_chosen.friction_cost_inr)} "
          f"({test_at_chosen.false_positives} good customers declined "
          f"@ {costs.inr(config.FALSE_POSITIVE_COST_INR)})")
    print(f"  block rate        : {test_at_chosen.block_rate:.2%} of all traffic")
    print(f"\n  >>> SAVINGS vs NAIVE BASELINE : {costs.inr(savings)}  ({savings_pct:.1f}% cheaper)")
    print(f"  >>> SAVINGS vs DOING NOTHING  : {costs.inr(nothing - test_at_chosen.total_cost_inr)}")
    print(f"  (oracle threshold would have saved a further "
          f"{costs.inr(test_at_chosen.total_cost_inr - oracle.total_cost_inr)} - "
          f"the price of honest threshold selection)")

    # ---------------------------------------------------------------- save
    joblib.dump(model, config.DETECTOR_PATH)
    joblib.dump(fe, config.FEATURES_PATH)

    report = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "dataset": config.DATASET_NAME,
        "data_dir": os.path.relpath(config.DATA_DIR, config.ROOT).replace("\\", "/"),
        "amount_to_inr": config.AMOUNT_TO_INR,
        "split": {
            "method": "temporal",
            "train_fraction": train_fraction,
            "split_transaction_dt": split_dt,
            "n_train": len(train_df), "n_valid": len(val_df), "n_test": len(test_df),
            "train_fraud_rate": float(train_df.isFraud.mean()),
            "valid_fraud_rate": float(val_df.isFraud.mean()),
            "test_fraud_rate": float(test_df.isFraud.mean()),
        },
        "cost_model": {
            "false_negative_cost": "full transaction amount (INR)",
            "false_positive_cost_inr": config.FALSE_POSITIVE_COST_INR,
            "amount_to_inr": config.AMOUNT_TO_INR,
        },
        "model": {
            "type": "XGBClassifier",
            "n_features": int(X_fit.shape[1]),
            "best_iteration": int(model.best_iteration),
            "scale_pos_weight": float(spw),
        },
        "threshold": {
            "deployed": threshold,
            "selected_on": "validation (latest 15% of train, by timestamp)",
            "selection_rule": (
                f"minimise total INR cost subject to flag rate <= "
                f"{config.MAX_FLAG_RATE:.0%} of traffic"
            ),
            "max_flag_rate": config.MAX_FLAG_RATE,
            "validation_capacity_capped": chosen.to_dict(),
            "validation_cost_optimal_unconstrained": unconstrained.to_dict(),
            "capacity_cap_cost_inr": chosen.total_cost_inr - unconstrained.total_cost_inr,
            "validation_cost_optimal": chosen.to_dict(),
            "validation_f1_optimal": f1_pick_val.to_dict(),
            "test_oracle_cost_optimal": oracle.to_dict(),
            "test_f1_optimal": f1_pick_test.to_dict(),
        },
        "test_metrics": {
            **test_at_chosen.to_dict(),
            "roc_auc": float(roc),
            "pr_auc": float(pr_auc),
            "positive_rate": float(y_test.mean()),
        },
        "baselines": {
            "naive_amount_p95": {**baseline.to_dict(), "amount_cutoff_inr": cutoff},
            "approve_everything_cost_inr": nothing,
            "block_everything_cost_inr": block_all,
        },
        "savings_vs_baseline_inr": savings,
        "savings_vs_baseline_pct": savings_pct,
        "train_seconds": round(time.time() - t0, 1),
    }
    with open(config.DETECTOR_REPORT_PATH, "w") as f:
        json.dump(report, f, indent=2)

    # Cached test-set scores: the verifier, explainer and evaluator all reuse
    # these instead of re-running the model, so every step reports on exactly
    # the same held-out rows.
    pd.DataFrame({
        "TransactionID": test_df["TransactionID"].to_numpy(),
        "TransactionDT": test_df["TransactionDT"].to_numpy(),
        "isFraud": y_test,
        "amount_inr": amt_test,
        "detector_score": p_test,
    }).to_csv(f"{config.MODELS_DIR}/test_scores.csv", index=False)

    print(f"\n  saved: {config.DETECTOR_PATH}")
    print(f"  saved: {config.FEATURES_PATH}")
    print(f"  saved: {config.DETECTOR_REPORT_PATH}")
    print(f"  done in {report['train_seconds']}s")

    # ---------------------------------------------- sanity gate before step 4
    ok = (0.0 < test_at_chosen.precision <= 1.0 and 0.0 < test_at_chosen.recall <= 1.0
          and savings > 0)
    print(f"\n  SANITY CHECK: precision/recall in (0,1] and savings positive -> "
          f"{'PASS' if ok else 'FAIL'}")
    if not ok:
        raise SystemExit("Detector sanity check failed - fix before building the verifier.")
    return report


def leakage_demo(train_fraction: float = config.TRAIN_FRACTION) -> None:
    """
    Quantify what a RANDOM split would have let us claim.

    This is run to produce a number for EVALUATION_METHODOLOGY.md, not because
    a random split is ever acceptable. The same model, same features, same
    hyperparameters - only the split changes.
    """
    from sklearn.model_selection import train_test_split

    print("\n" + "=" * 74)
    print("LEAKAGE DEMONSTRATION - random split vs temporal split")
    print("=" * 74)
    df = load_raw()

    # --- temporal (the honest one)
    tr, te, _ = temporal_split(df, train_fraction)
    fe = FeatureEngineer().fit(tr)
    m = build_model(scale_pos_weight=(len(tr) - tr.isFraud.sum()) / max(tr.isFraud.sum(), 1))
    m.set_params(early_stopping_rounds=None, n_estimators=300)
    m.fit(fe.transform(tr), tr["isFraud"], verbose=False)
    p = m.predict_proba(fe.transform(te))[:, 1]
    t_roc = roc_auc_score(te["isFraud"], p)
    t_pr = average_precision_score(te["isFraud"], p)

    # --- random (the one that inflates)
    rtr, rte = train_test_split(df, train_size=train_fraction, random_state=config.RANDOM_SEED,
                                stratify=df["isFraud"])
    fe2 = FeatureEngineer().fit(rtr)
    m2 = build_model(scale_pos_weight=(len(rtr) - rtr.isFraud.sum()) / max(rtr.isFraud.sum(), 1))
    m2.set_params(early_stopping_rounds=None, n_estimators=300)
    m2.fit(fe2.transform(rtr), rtr["isFraud"], verbose=False)
    p2 = m2.predict_proba(fe2.transform(rte))[:, 1]
    r_roc = roc_auc_score(rte["isFraud"], p2)
    r_pr = average_precision_score(rte["isFraud"], p2)

    print(f"  temporal split : ROC-AUC {t_roc:.4f} | PR-AUC {t_pr:.4f}   <- what we report")
    print(f"  random split   : ROC-AUC {r_roc:.4f} | PR-AUC {r_pr:.4f}   <- inflated")
    print(f"  inflation      : ROC-AUC {r_roc - t_roc:+.4f} | PR-AUC {r_pr - t_pr:+.4f} "
          f"({100 * (r_pr - t_pr) / t_pr:+.1f}% relative on PR-AUC)")
    print("  A random split lets the model train on transactions that happened AFTER")
    print("  the ones it is scored on. Fraud rings, compromised card ranges and device")
    print("  fingerprints persist across neighbouring transactions, so the model")
    print("  effectively memorises the answer key.")
    with open(f"{config.OUTPUTS_DIR}/leakage_demo.json", "w") as f:
        json.dump({"temporal": {"roc_auc": t_roc, "pr_auc": t_pr},
                   "random": {"roc_auc": r_roc, "pr_auc": r_pr},
                   "pr_auc_inflation": r_pr - t_pr,
                   "roc_auc_inflation": r_roc - t_roc}, f, indent=2)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--leakage-demo", action="store_true",
                    help="also train on a random split to quantify the leakage")
    a = ap.parse_args()
    train()
    if a.leakage_demo:
        leakage_demo()
