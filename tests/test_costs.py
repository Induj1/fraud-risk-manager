"""
Cost model tests.

These pin down the behaviour the whole project rests on: a false negative
costs the transaction amount, a false positive costs a flat fee, and the
chosen threshold is the one that minimises the sum — not the one that
maximises F1. If any of these break, every headline number is wrong.
"""
from __future__ import annotations

import numpy as np
import pytest

from src import config, costs


def test_false_negative_costs_the_full_amount():
    """One missed fraud of Rs 5,000 costs exactly Rs 5,000."""
    y = np.array([1])
    scores = np.array([0.0])           # scored low -> allowed through
    amounts = np.array([5000.0])
    b = costs.cost_at_threshold(y, scores, amounts, threshold=0.5)

    assert b.false_negatives == 1
    assert b.true_positives == 0
    assert b.fraud_amount_missed_inr == pytest.approx(5000.0)
    assert b.total_cost_inr == pytest.approx(5000.0)


def test_false_positive_costs_the_flat_fee_regardless_of_amount():
    """A wrongly-blocked Rs 1 and a wrongly-blocked Rs 1,00,000 cost the same."""
    y = np.array([0, 0])
    scores = np.array([1.0, 1.0])      # both blocked
    small = costs.cost_at_threshold(y[:1], scores[:1], np.array([1.0]), 0.5)
    large = costs.cost_at_threshold(y[:1], scores[:1], np.array([100_000.0]), 0.5)

    assert small.total_cost_inr == pytest.approx(config.FALSE_POSITIVE_COST_INR)
    assert large.total_cost_inr == pytest.approx(config.FALSE_POSITIVE_COST_INR)


def test_correct_decisions_are_free():
    """A caught fraud and an allowed legitimate payment both cost nothing."""
    y = np.array([1, 0])
    scores = np.array([0.9, 0.1])
    amounts = np.array([9999.0, 9999.0])
    b = costs.cost_at_threshold(y, scores, amounts, threshold=0.5)

    assert (b.true_positives, b.true_negatives) == (1, 1)
    assert (b.false_positives, b.false_negatives) == (0, 0)
    assert b.total_cost_inr == pytest.approx(0.0)


def test_threshold_is_inclusive_at_the_boundary():
    """score == threshold must block, matching the >= used at serving time."""
    b = costs.cost_at_threshold(np.array([1]), np.array([0.3]), np.array([100.0]), 0.3)
    assert b.true_positives == 1


def test_precision_recall_f1_match_the_confusion_matrix():
    y = np.array([1, 1, 0, 0, 0])
    scores = np.array([0.9, 0.1, 0.9, 0.1, 0.1])   # 1 TP, 1 FN, 1 FP, 2 TN
    amounts = np.full(5, 100.0)
    b = costs.cost_at_threshold(y, scores, amounts, 0.5)

    assert (b.true_positives, b.false_negatives, b.false_positives, b.true_negatives) == (1, 1, 1, 2)
    assert b.precision == pytest.approx(0.5)
    assert b.recall == pytest.approx(0.5)
    assert b.f1 == pytest.approx(0.5)
    assert b.block_rate == pytest.approx(2 / 5)


def test_cost_optimal_and_f1_optimal_can_disagree():
    """
    The project's central claim, reduced to a minimal case.

    One huge fraud scored just below a cluster of small legitimate payments.
    Blocking aggressively catches the fraud at the price of a few flat FP fees,
    which is far cheaper. F1 prefers the precise-but-lossy threshold.
    """
    rng = np.random.default_rng(0)

    # 300 legitimate payments spread across the low score range.
    legit_scores = rng.uniform(0.0, 0.5, size=300)
    # 20 small frauds the model scores confidently — cheap to catch precisely,
    # which is exactly what maximises F1.
    small_fraud_scores = rng.uniform(0.80, 0.95, size=20)
    # One catastrophic fraud the model badly underrates. Catching it means
    # blocking most of the legitimate range with it.
    huge_fraud_score = 0.10

    scores = np.concatenate([legit_scores, small_fraud_scores, [huge_fraud_score]])
    y = np.concatenate([np.zeros(300, int), np.ones(20, int), [1]])
    amounts = np.concatenate([np.full(300, 100.0), np.full(20, 100.0), [1_000_000.0]])

    sweep = costs.sweep_thresholds(y, scores, amounts)
    by_cost = costs.best_by_cost(sweep)
    by_f1 = costs.best_by_f1(sweep)

    # F1 is maximised by the precise, high threshold that ignores the big loss.
    assert by_f1.threshold > by_cost.threshold
    assert by_f1.false_negatives >= 1, "the F1 choice lets the expensive fraud through"

    # Cost is minimised by accepting a lot of friction to stop the big loss.
    assert by_cost.recall == 1.0, "cost optimum must catch the expensive fraud"
    assert by_cost.total_cost_inr < by_f1.total_cost_inr, (
        "the F1 choice should be more expensive here — that is the whole argument"
    )
    # And the gap should be large, not marginal.
    assert by_f1.total_cost_inr > 5 * by_cost.total_cost_inr


def test_sweep_finds_the_global_minimum():
    rng = np.random.default_rng(1)
    n = 500
    y = (rng.random(n) < 0.05).astype(int)
    scores = np.clip(rng.normal(0.3, 0.2, n) + y * 0.4, 0, 1)
    amounts = rng.uniform(100, 10_000, n)

    sweep = costs.sweep_thresholds(y, scores, amounts)
    best = costs.best_by_cost(sweep)
    assert best.total_cost_inr == min(b.total_cost_inr for b in sweep)


def test_naive_baseline_blocks_exactly_above_the_cutoff():
    y = np.array([0, 1, 0, 1])
    amounts = np.array([100.0, 200.0, 5000.0, 9000.0])
    b = costs.naive_amount_baseline(y, amounts, amount_cutoff_inr=1000.0)

    # blocked: 5000 (legit -> FP) and 9000 (fraud -> TP); allowed: 100, 200(fraud -> FN)
    assert b.false_positives == 1
    assert b.true_positives == 1
    assert b.false_negatives == 1
    assert b.total_cost_inr == pytest.approx(200.0 + config.FALSE_POSITIVE_COST_INR)


def test_do_nothing_loses_every_rupee_of_fraud():
    y = np.array([1, 0, 1])
    amounts = np.array([500.0, 9999.0, 1500.0])
    assert costs.do_nothing_cost(y, amounts) == pytest.approx(2000.0)


def test_block_everything_charges_only_the_legitimate():
    y = np.array([1, 0, 0])
    amounts = np.array([500.0, 100.0, 100.0])
    assert costs.block_everything_cost(y, amounts) == pytest.approx(
        2 * config.FALSE_POSITIVE_COST_INR
    )


def test_fp_cost_override_is_respected():
    y, scores, amounts = np.array([0]), np.array([1.0]), np.array([10.0])
    b = costs.cost_at_threshold(y, scores, amounts, 0.5, fp_cost=999.0)
    assert b.total_cost_inr == pytest.approx(999.0)


def test_raising_fp_cost_never_lowers_the_optimal_threshold():
    """Sanity of the sensitivity story: more friction cost -> block less."""
    rng = np.random.default_rng(2)
    n = 800
    y = (rng.random(n) < 0.05).astype(int)
    scores = np.clip(rng.normal(0.3, 0.2, n) + y * 0.35, 0, 1)
    amounts = rng.uniform(100, 8000, n)

    thresholds = [
        costs.best_by_cost(costs.sweep_thresholds(y, scores, amounts, 200, fp_cost=fp)).threshold
        for fp in (25, 100, 400, 1600)
    ]
    assert thresholds == sorted(thresholds), thresholds


@pytest.mark.parametrize(
    "value,expected",
    [
        (0, "Rs 0.00"),
        (100, "Rs 100.00"),
        (1000, "Rs 1,000.00"),
        (100000, "Rs 1,00,000.00"),        # Indian grouping: lakh
        (10000000, "Rs 1,00,00,000.00"),   # crore
    ],
)
def test_inr_uses_indian_digit_grouping(value, expected):
    assert costs.inr(value) == expected


def test_inr_handles_negatives():
    assert costs.inr(-1500).startswith("-Rs 1,500")


# ------------------------------------------------- operational capacity limit

def test_capacity_cap_is_respected():
    """The deployed threshold must never flag more than the budget allows."""
    rng = np.random.default_rng(3)
    n = 2000
    y = (rng.random(n) < 0.05).astype(int)
    scores = np.clip(rng.normal(0.3, 0.25, n) + y * 0.3, 0, 1)
    amounts = rng.uniform(100, 50_000, n)

    sweep = costs.sweep_thresholds(y, scores, amounts)
    for cap in (0.05, 0.10, 0.25):
        best = costs.best_by_cost_within_capacity(sweep, max_flag_rate=cap)
        assert best.block_rate <= cap + 1e-9, f"cap {cap} violated: {best.block_rate}"


def test_capacity_cap_picks_the_cheapest_feasible_option():
    rng = np.random.default_rng(4)
    n = 1500
    y = (rng.random(n) < 0.05).astype(int)
    scores = np.clip(rng.normal(0.3, 0.25, n) + y * 0.3, 0, 1)
    amounts = rng.uniform(100, 50_000, n)

    sweep = costs.sweep_thresholds(y, scores, amounts)
    cap = 0.10
    best = costs.best_by_cost_within_capacity(sweep, max_flag_rate=cap)
    feasible = [b.total_cost_inr for b in sweep if b.block_rate <= cap]
    assert best.total_cost_inr == min(feasible)


def test_capacity_cap_never_beats_the_unconstrained_optimum_on_cost():
    """A constraint can only ever cost more. That price is what we report."""
    rng = np.random.default_rng(5)
    n = 1500
    y = (rng.random(n) < 0.05).astype(int)
    scores = np.clip(rng.normal(0.3, 0.25, n) + y * 0.3, 0, 1)
    amounts = rng.uniform(100, 50_000, n)

    sweep = costs.sweep_thresholds(y, scores, amounts)
    capped = costs.best_by_cost_within_capacity(sweep, max_flag_rate=0.05)
    free = costs.best_by_cost(sweep)
    assert capped.total_cost_inr >= free.total_cost_inr


def test_impossible_cap_returns_the_most_conservative_threshold():
    """With a cap nothing satisfies, never silently exceed it."""
    y = np.array([0, 1, 0, 1])
    scores = np.array([0.9, 0.9, 0.9, 0.9])       # everything flags together
    amounts = np.full(4, 1000.0)
    sweep = costs.sweep_thresholds(y, scores, amounts)
    best = costs.best_by_cost_within_capacity(sweep, max_flag_rate=0.0)
    assert best.block_rate == min(b.block_rate for b in sweep)
