"""
The cost model. Every threshold decision in this repo traces back to here.

Accuracy and F1 are the wrong objective on a 96.5% / 3.5% problem. A model
that blocks nothing scores 96.5% accuracy and loses every rupee of fraud. What
the business actually cares about is total expected loss in rupees:

    FALSE NEGATIVE  -> the full transaction amount is gone (chargeback,
                       goods shipped, funds settled to a mule account)
    FALSE POSITIVE  -> a flat customer-friction cost: a good customer was
                       declined, contacts support, retries or churns
    TRUE POSITIVE   -> 0 (the loss was prevented)
    TRUE NEGATIVE   -> 0 (nothing happened)

The flat false-positive cost is a simplification and is called out as such in
EVALUATION_METHODOLOGY.md - in reality friction cost scales with customer
lifetime value. It is configurable (config.FALSE_POSITIVE_COST_INR) and the
evaluation includes a sensitivity sweep over it.

DEFENSE-ONLY: this module prices the cost of failing to stop fraud. It
contains nothing that assists in committing it.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np

from . import config


@dataclass
class CostBreakdown:
    threshold: float
    true_positives: int
    false_positives: int
    true_negatives: int
    false_negatives: int
    fraud_amount_caught_inr: float
    fraud_amount_missed_inr: float
    friction_cost_inr: float
    total_cost_inr: float
    precision: float
    recall: float
    f1: float
    block_rate: float

    def to_dict(self) -> dict:
        return asdict(self)


def cost_at_threshold(
    y_true: np.ndarray,
    y_score: np.ndarray,
    amounts_inr: np.ndarray,
    threshold: float,
    fp_cost: float | None = None,
) -> CostBreakdown:
    """Full confusion + rupee cost for one decision threshold."""
    fp_cost = config.FALSE_POSITIVE_COST_INR if fp_cost is None else fp_cost

    y_true = np.asarray(y_true).astype(bool)
    blocked = np.asarray(y_score) >= threshold
    amounts_inr = np.asarray(amounts_inr, dtype=float)

    tp = blocked & y_true
    fp = blocked & ~y_true
    fn = ~blocked & y_true
    tn = ~blocked & ~y_true

    caught = float(amounts_inr[tp].sum())
    missed = float(amounts_inr[fn].sum())          # money actually lost
    friction = float(fp.sum()) * fp_cost           # cost of annoying good users
    total = missed + friction

    n_tp, n_fp, n_fn = int(tp.sum()), int(fp.sum()), int(fn.sum())
    precision = n_tp / (n_tp + n_fp) if (n_tp + n_fp) else 0.0
    recall = n_tp / (n_tp + n_fn) if (n_tp + n_fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    return CostBreakdown(
        threshold=float(threshold),
        true_positives=n_tp,
        false_positives=n_fp,
        true_negatives=int(tn.sum()),
        false_negatives=n_fn,
        fraud_amount_caught_inr=caught,
        fraud_amount_missed_inr=missed,
        friction_cost_inr=friction,
        total_cost_inr=total,
        precision=precision,
        recall=recall,
        f1=f1,
        block_rate=float(blocked.mean()),
    )


def sweep_thresholds(
    y_true: np.ndarray,
    y_score: np.ndarray,
    amounts_inr: np.ndarray,
    n_points: int = 400,
    fp_cost: float | None = None,
) -> list[CostBreakdown]:
    """Evaluate the cost curve across the whole score range."""
    y_score = np.asarray(y_score, dtype=float)
    # Sweep over score quantiles so the grid is dense where the scores are.
    qs = np.linspace(0.0, 1.0, n_points)
    grid = np.unique(np.quantile(y_score, qs))
    grid = np.unique(np.concatenate([grid, np.linspace(0.001, 0.999, n_points)]))
    return [cost_at_threshold(y_true, y_score, amounts_inr, t, fp_cost) for t in grid]


def best_by_cost(breakdowns: list[CostBreakdown]) -> CostBreakdown:
    """The threshold that minimises total rupee cost. This is the objective."""
    return min(breakdowns, key=lambda b: (b.total_cost_inr, -b.threshold))


def best_by_cost_within_capacity(
    breakdowns: list[CostBreakdown],
    max_flag_rate: float | None = None,
) -> CostBreakdown:
    """
    Cheapest threshold that flags no more than `max_flag_rate` of traffic.

    This is the deployed objective. Pure cost minimisation ignores that every
    flagged transaction consumes either a customer's patience or an analyst's
    time, and on real data it happily flags half the book. Constraining the
    flag rate turns the model output into a policy a team can actually run.

    If no threshold satisfies the budget (possible with a pathological cost
    model), the most conservative available threshold is returned rather than
    silently exceeding the constraint.
    """
    cap = config.MAX_FLAG_RATE if max_flag_rate is None else max_flag_rate
    feasible = [b for b in breakdowns if b.block_rate <= cap]
    if not feasible:
        return min(breakdowns, key=lambda b: b.block_rate)
    return min(feasible, key=lambda b: (b.total_cost_inr, -b.threshold))


def best_by_f1(breakdowns: list[CostBreakdown]) -> CostBreakdown:
    """F1-optimal threshold - reported ONLY to show what it would have cost."""
    return max(breakdowns, key=lambda b: (b.f1, -b.threshold))


def naive_amount_baseline(
    y_true: np.ndarray,
    amounts_inr: np.ndarray,
    amount_cutoff_inr: float,
    fp_cost: float | None = None,
) -> CostBreakdown:
    """
    The thing we have to beat: "block every transaction above the 95th
    percentile amount". No model, no features, one number. If a trained
    detector cannot beat this, it is not worth deploying.

    The cutoff is computed on TRAIN amounts and applied to TEST, same as any
    other fitted parameter.
    """
    amounts_inr = np.asarray(amounts_inr, dtype=float)
    # Score = the amount itself; threshold = the cutoff. Reuses the same maths.
    return cost_at_threshold(y_true, amounts_inr, amounts_inr, amount_cutoff_inr, fp_cost)


def do_nothing_cost(y_true: np.ndarray, amounts_inr: np.ndarray) -> float:
    """Approve everything: lose 100% of fraud, annoy nobody."""
    y_true = np.asarray(y_true).astype(bool)
    return float(np.asarray(amounts_inr, dtype=float)[y_true].sum())


def block_everything_cost(
    y_true: np.ndarray, amounts_inr: np.ndarray, fp_cost: float | None = None
) -> float:
    """Decline everything: lose no fraud, annoy every good customer."""
    fp_cost = config.FALSE_POSITIVE_COST_INR if fp_cost is None else fp_cost
    y_true = np.asarray(y_true).astype(bool)
    return float((~y_true).sum()) * fp_cost


def inr(x: float) -> str:
    """Format a rupee amount with Indian digit grouping (lakh / crore)."""
    neg = x < 0
    n = f"{abs(x):.2f}"
    whole, frac = n.split(".")
    if len(whole) > 3:
        head, tail = whole[:-3], whole[-3:]
        parts = []
        while len(head) > 2:
            parts.insert(0, head[-2:])
            head = head[:-2]
        if head:
            parts.insert(0, head)
        whole = ",".join(parts + [tail])
    return f"{'-' if neg else ''}Rs {whole}.{frac}"
