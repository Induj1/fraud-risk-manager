"""
Step 8: FastAPI live inference service.

    POST /score              score one transaction -> decision + SHAP explanation
    GET  /audit-log          the append-only decision trail (newest last)
    GET  /health             liveness + which artefacts are loaded
    GET  /metrics            running totals for the dashboard
    GET  /audit-log/verify   recompute the hash chain
    GET  /sample-transaction pull a real held-out transaction to populate the UI

Run:  uvicorn api:app --reload --port 8000

DEFENSE-ONLY: this service scores transactions for risk and records why. It
exposes no capability to design, optimise, or evade fraud. There is no
endpoint that reveals the decision boundary in a form usable for probing:
/sample-transaction returns rows from the held-out set as fixtures for the
demo UI, and the service is intended to run inside a trusted network.
"""
from __future__ import annotations

import json
import os
import threading
from contextlib import asynccontextmanager
from typing import Any

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src import config, costs
from src.pipeline import PIPELINE_VERSION, FraudRiskPipeline
from src.verifier import AUTO_ALLOW, AUTO_BLOCK, ESCALATE

STATE: dict[str, Any] = {}
_LOCK = threading.Lock()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load models once at startup - never per request."""
    missing = [p for p in (config.DETECTOR_PATH, config.VERIFIER_PATH,
                           config.FEATURES_PATH) if not os.path.exists(p)]
    if missing:
        raise RuntimeError(
            "Missing model artefacts: " + ", ".join(missing) +
            "\nRun, in order:\n"
            "  python data/generate_synthetic_data.py\n"
            "  python -m src.train_detector\n"
            "  python -m src.verifier")

    STATE["pipeline"] = FraudRiskPipeline()
    STATE["detector_report"] = json.load(open(config.DETECTOR_REPORT_PATH))
    summary_path = os.path.join(config.OUTPUTS_DIR, "evaluation_summary.json")
    STATE["evaluation"] = json.load(open(summary_path)) if os.path.exists(summary_path) else None

    # Held-out rows kept in memory purely as demo fixtures for the UI form.
    try:
        from src.features import load_raw, temporal_split
        _, test_df, _ = temporal_split(load_raw())
        STATE["test_df"] = test_df
    except Exception:
        STATE["test_df"] = None

    # Precompute the risky/safe index pools ONCE. Reading the 177k-row
    # test_scores.csv per request made /sample-transaction take seconds, which
    # was slow enough that the dashboard's "load example" sometimes had not
    # resolved before the user pressed score.
    STATE["sample_pools"] = {}
    scores_path = os.path.join(config.MODELS_DIR, "test_scores.csv")
    if STATE["test_df"] is not None and os.path.exists(scores_path):
        try:
            scored = pd.read_csv(scores_path, usecols=["action"])
            STATE["sample_pools"] = {
                "risky": np.flatnonzero(scored["action"].to_numpy() == AUTO_BLOCK),
                "safe": np.flatnonzero(scored["action"].to_numpy() == AUTO_ALLOW),
            }
        except Exception:
            STATE["sample_pools"] = {}

    yield
    STATE.clear()


app = FastAPI(
    title="Fraud Risk Manager",
    description="Detector + verifier + auto-responder with a bounded, "
                "explainable, auditable decision for every transaction.",
    version=PIPELINE_VERSION,
    lifespan=lifespan,
)

# Serve the generated evaluation charts so the dashboard can embed them
# alongside the live figures, rather than shipping a second copy of the PNGs.
if os.path.isdir(config.OUTPUTS_DIR):
    app.mount("/charts", StaticFiles(directory=config.OUTPUTS_DIR), name="charts")

# The dashboard is served from a different port in development.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


# ------------------------------------------------------------------- schema
class Transaction(BaseModel):
    """
    A transaction to score. Only TransactionAmt is required - every other
    IEEE-CIS field is optional, because missing data is itself a fraud signal
    and the model handles NaN natively. Unknown extra fields are accepted and
    passed through to the feature layer, which selects columns by name.
    """
    model_config = {"extra": "allow"}

    TransactionAmt: float = Field(..., ge=0, description="Amount (INR)")
    TransactionID: int | None = Field(None, description="Optional client reference")
    TransactionDT: int | None = Field(None, description="Seconds since dataset epoch")
    ProductCD: str | None = None
    card1: int | None = None
    card4: str | None = Field(None, description="visa / mastercard / ...")
    card6: str | None = Field(None, description="debit / credit")
    addr1: float | None = None
    P_emaildomain: str | None = None
    R_emaildomain: str | None = None
    DeviceType: str | None = None
    DeviceInfo: str | None = None


class ScoreResponse(BaseModel):
    model_config = {"extra": "allow"}
    transaction_id: int
    action: str
    reason: str
    amount_inr: float
    models: dict
    explanation: dict | None
    sequence: int


# ----------------------------------------------------------------- helpers
def _pipeline() -> FraudRiskPipeline:
    pipe = STATE.get("pipeline")
    if pipe is None:
        raise HTTPException(503, "Models are not loaded.")
    return pipe


# ------------------------------------------------------------------ routes
@app.get("/health")
def health() -> dict:
    pipe = STATE.get("pipeline")
    rep = STATE.get("detector_report") or {}
    return {
        "status": "ok" if pipe else "degraded",
        "pipeline_version": PIPELINE_VERSION,
        "models_loaded": {
            "detector": pipe is not None,
            "verifier": pipe is not None,
            "feature_engineer": pipe is not None,
        },
        "decision_threshold": getattr(pipe, "threshold", None),
        "model_trained_at": rep.get("generated_at"),
        "dataset": config.DATASET_NAME,
        "data_source": config.DATA_DIR,
        # TransactionAmt is USD in the real IEEE-CIS data; the cost model is in
        # rupees. The UI needs this to label its amount input honestly.
        "amount_to_inr": config.AMOUNT_TO_INR,
        "audit_log_records": len(pipe.audit.read()) if pipe else 0,
        "cost_model": {
            "false_negative": "full transaction amount",
            "false_positive_inr": config.FALSE_POSITIVE_COST_INR,
        },
    }


@app.post("/score", response_model=ScoreResponse)
def score(txn: Transaction) -> dict:
    """Score one transaction. Writes to the audit log before returning."""
    pipe = _pipeline()
    payload = txn.model_dump(exclude_none=True)
    if "TransactionDT" not in payload:
        payload["TransactionDT"] = 0

    with _LOCK:                      # the pipeline and audit log are not reentrant
        # The synthetic id is derived INSIDE the lock. Reading pipe._seq outside
        # it let two concurrent requests derive the same id before either had
        # incremented the counter.
        if "TransactionID" not in payload:
            payload["TransactionID"] = 900_000_000 + pipe._seq + 1
        try:
            return pipe.score_one(payload)
        except Exception as e:
            raise HTTPException(400, f"Could not score transaction: {e}")


@app.get("/audit-log")
def audit_log(
    limit: int = Query(50, ge=1, le=2000),
    since: int | None = Query(None, description="Return records with sequence > since"),
    action: str | None = Query(None, description="Filter by action"),
) -> dict:
    pipe = _pipeline()
    records = pipe.audit.read(since_id=since)
    if action:
        records = [r for r in records if r.get("action") == action]
    total = len(records)
    return {
        "total_matching": total,
        "returned": min(limit, total),
        "latest_sequence": records[-1]["sequence"] if records else 0,
        "records": records[-limit:],
    }


@app.get("/audit-log/verify")
def verify_chain() -> dict:
    """Recompute the SHA-256 chain over the whole log."""
    return _pipeline().audit.verify_chain()


@app.get("/metrics")
def metrics() -> dict:
    """
    Running totals over everything this service has decided.

    MONEY-SAVED ACCOUNTING - stated plainly because it involves an assumption:
      our cost   = fraud allowed through (full amount)
                 + friction on wrongly auto-blocked good customers (flat)
                 + a flat analyst cost per escalation
      baseline   = the naive "block above the 95th percentile amount" rule,
                   priced with the same FN/FP costs
      saved      = baseline - ours

    ESCALATIONS ARE ASSUMED TO BE RESOLVED CORRECTLY by the human reviewer, at
    MANUAL_REVIEW_COST_INR each. That is an optimistic assumption about human
    accuracy and it is called out in EVALUATION_METHODOLOGY.md. Ground truth is
    only present for replayed held-out transactions; ad-hoc scored ones are
    counted in the volume totals but not in the money figures.
    """
    pipe = _pipeline()
    records = pipe.audit.read()

    counts = {AUTO_BLOCK: 0, ESCALATE: 0, AUTO_ALLOW: 0}
    for r in records:
        counts[r["action"]] = counts.get(r["action"], 0) + 1
    total = len(records)

    labelled = [r for r in records if "ground_truth_is_fraud" in r]
    fraud_caught = fraud_missed = 0
    our_cost = base_cost = 0.0
    caught_value = missed_value = 0.0

    cutoff = (STATE.get("detector_report", {})
              .get("baselines", {}).get("naive_amount_p95", {})
              .get("amount_cutoff_inr", float("inf")))

    for r in labelled:
        amt = float(r["amount_inr"])
        is_fraud = bool(r["ground_truth_is_fraud"])
        act = r["action"]

        if act == AUTO_ALLOW:
            if is_fraud:
                fraud_missed += 1
                missed_value += amt
                our_cost += amt
        elif act == AUTO_BLOCK:
            if is_fraud:
                fraud_caught += 1
                caught_value += amt
            else:
                our_cost += config.FALSE_POSITIVE_COST_INR
        else:                                   # ESCALATE -> human resolves it
            our_cost += config.MANUAL_REVIEW_COST_INR
            if is_fraud:
                fraud_caught += 1
                caught_value += amt

        # same transaction under the naive baseline
        if amt >= cutoff:
            if not is_fraud:
                base_cost += config.FALSE_POSITIVE_COST_INR
        elif is_fraud:
            base_cost += amt

    ev = STATE.get("evaluation") or {}
    return {
        "transactions_scored": total,
        "actions": counts,
        "action_rates": {k: (v / total if total else 0.0) for k, v in counts.items()},
        "escalation_rate": counts[ESCALATE] / total if total else 0.0,
        "auto_block_rate": counts[AUTO_BLOCK] / total if total else 0.0,
        "labelled_transactions": len(labelled),
        "fraud_caught": fraud_caught,
        "fraud_missed": fraud_missed,
        "fraud_value_caught_inr": round(caught_value, 2),
        "fraud_value_missed_inr": round(missed_value, 2),
        "our_cost_inr": round(our_cost, 2),
        "naive_baseline_cost_inr": round(base_cost, 2),
        "money_saved_vs_baseline_inr": round(base_cost - our_cost, 2),
        "assumptions": {
            "escalations_resolved_correctly_by_human": True,
            "manual_review_cost_inr": config.MANUAL_REVIEW_COST_INR,
            "false_positive_cost_inr": config.FALSE_POSITIVE_COST_INR,
            "note": "Money figures cover only transactions with known ground "
                    "truth (replayed held-out rows).",
        },
        "held_out_evaluation": {
            "roc_auc": ev.get("detector", {}).get("roc_auc"),
            "pr_auc": ev.get("detector", {}).get("pr_auc"),
            "precision": ev.get("detector", {}).get("precision"),
            "recall": ev.get("detector", {}).get("recall"),
            "threshold": ev.get("detector", {}).get("threshold"),
            "savings_vs_baseline_inr": ev.get("comparison_inr", {}).get("savings_vs_baseline"),
            "savings_vs_baseline_pct": ev.get("comparison_inr", {}).get("savings_vs_baseline_pct"),
            "f1_choice_would_cost_extra_inr": ev.get("comparison_inr", {})
                                                .get("f1_choice_would_cost_extra"),
        } if ev else None,
    }


@app.get("/sample-transaction")
def sample_transaction(
    kind: str = Query("random", pattern="^(random|risky|safe)$")
) -> dict:
    """A real held-out transaction, as a fixture to populate the demo form."""
    test_df: pd.DataFrame | None = STATE.get("test_df")
    if test_df is None:
        raise HTTPException(503, "Test data is not available on this instance.")

    pool = STATE.get("sample_pools", {}).get(kind)
    if pool is not None and len(pool):
        idx = int(np.random.choice(pool))
    else:
        idx = int(np.random.randint(len(test_df)))

    row = test_df.iloc[idx]

    # Return the FULL feature set, not a hand-picked subset. The form only
    # exposes a handful of fields, but the model scores on 456 features - so a
    # partial payload would score nothing like the transaction it came from,
    # and "load a risky example" would produce a low-risk decision. The UI
    # keeps the full row as hidden context and overlays the user's edits.
    drop = {"isFraud", "TransactionID", "_has_identity"}
    full: dict = {}
    for col in test_df.columns:
        if col in drop:
            continue
        v = row[col]
        if pd.isna(v):
            continue
        full[col] = v.item() if hasattr(v, "item") else v

    # The subset the form renders as editable inputs.
    editable = ["TransactionAmt", "ProductCD", "card6", "P_emaildomain",
                "R_emaildomain", "D1", "DeviceType", "DeviceInfo", "C1"]

    return {
        "kind": kind,
        "transaction": {k: full[k] for k in editable if k in full},
        "full_transaction": full,
        "note": "Ground truth is deliberately not returned - the demo should "
                "show the decision being made, not the answer. full_transaction "
                "carries every field so the scored result matches the real row.",
    }


@app.get("/")
def root() -> dict:
    return {
        "service": "Fraud Risk Manager",
        "track": "Razorpay AI Buildathon 2026 - Track 02 (AI Risk Manager)",
        "compliance": "DEFENSE-ONLY. Nothing in this codebase can be repurposed "
                      "to design, optimise, or evade fraud detection.",
        "endpoints": ["/score", "/audit-log", "/audit-log/verify", "/metrics",
                      "/health", "/sample-transaction", "/docs"],
    }
