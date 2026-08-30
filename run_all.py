#!/usr/bin/env python
"""
Cross-platform equivalent of `make all` — runs the whole pipeline in order.

    python run_all.py              # full run on the configured dataset
    python run_all.py --fast       # smaller synthetic dataset, quicker
    python run_all.py --skip-data  # keep the existing dataset, retrain only

Each stage self-checks before the next one is allowed to depend on it:
  train_detector  asserts precision/recall are in (0,1] and savings are positive
  verifier        refuses to save unless the action buckets are separated
  explain         asserts SHAP additivity to 1e-3
  pipeline        asserts all three action types appear and the chain verifies

The run stops at the first failure rather than producing a report from a
half-broken pipeline.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time

STAGES: list[tuple[str, list[str]]] = [
    ("Generate synthetic dataset", [sys.executable, "data/generate_synthetic_data.py"]),
    ("Train detector + leakage demo", [sys.executable, "-m", "src.train_detector", "--leakage-demo"]),
    ("Train verifier + agreement gate", [sys.executable, "-m", "src.verifier"]),
    ("SHAP explanations", [sys.executable, "-m", "src.explain"]),
    ("Pipeline replay + audit log", [sys.executable, "-m", "src.pipeline"]),
    ("Evaluation, charts, robustness", [sys.executable, "-m", "src.evaluate"]),
]


def run(name: str, cmd: list[str], index: int, total: int) -> float:
    bar = "=" * 74
    print(f"\n{bar}\n[{index}/{total}] {name}\n{bar}", flush=True)
    t0 = time.perf_counter()
    result = subprocess.run(cmd)
    elapsed = time.perf_counter() - t0
    if result.returncode != 0:
        print(f"\nFAILED at stage {index}/{total}: {name}", file=sys.stderr)
        print(f"  command: {' '.join(cmd)}", file=sys.stderr)
        print("  Stopping — later stages would report on a broken pipeline.",
              file=sys.stderr)
        sys.exit(result.returncode)
    print(f"\n  [{index}/{total}] {name} — ok in {elapsed:.1f}s", flush=True)
    return elapsed


def main() -> None:
    ap = argparse.ArgumentParser(description="Run the full fraud pipeline in order")
    ap.add_argument("--fast", action="store_true",
                    help="generate a smaller dataset (40k rows) for a quick run")
    ap.add_argument("--skip-data", action="store_true",
                    help="reuse the existing dataset instead of regenerating")
    args = ap.parse_args()

    # Which dataset will the pipeline actually use? config auto-detects the
    # real IEEE-CIS download when present. Regenerating synthetic data in that
    # case would be pure confusion: the file would be written and then ignored.
    from src import config

    print(f"dataset: {config.DATASET_NAME}")
    print(f"  path : {config.DATA_DIR}")
    print(f"  INR  : TransactionAmt x {config.AMOUNT_TO_INR}")

    stages = list(STAGES)
    using_real = config.DATA_DIR == config.IEEE_DIR

    if using_real or args.skip_data:
        if using_real and not args.skip_data:
            print("\n  Real IEEE-CIS data detected — skipping synthetic generation.")
            print("  (Force synthetic with FRM_DATA_DIR=data/synthetic)")
        stages = stages[1:]
    elif args.fast:
        stages[0] = (stages[0][0] + " (40k rows)",
                     stages[0][1] + ["--rows", "40000"])

    total = len(stages)
    t0 = time.perf_counter()
    for i, (name, cmd) in enumerate(stages, start=1):
        run(name, cmd, i, total)

    print("\n" + "=" * 74)
    print(f"ALL {total} STAGES PASSED in {time.perf_counter() - t0:.1f}s")
    print("=" * 74)
    print("  outputs/evaluation_summary.json   every number the docs quote")
    print("  outputs/*.png                     evaluation charts")
    print("  outputs/audit_log.jsonl           hash-chained decision log")
    print("\nNext:")
    print("  python -m uvicorn api:app --port 8000")
    print("  cd dashboard && npm install && npm run dev")


if __name__ == "__main__":
    main()
