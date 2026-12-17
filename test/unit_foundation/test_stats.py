"""Tests for the bootstrap confidence intervals used in every reported error bar.

The properties here are load-bearing: other code (eval tables, curve CSV export) relies
on the interval never leaving the metric's valid range, and on published intervals being
reproducible.
"""

import numpy as np
import pytest

from platoltl.utils.stats import Interval, bootstrap_ci, format_ci

# ---------------------------------------------------------------------------
# Range-respecting property
# ---------------------------------------------------------------------------


def test_ci_never_leaves_observed_range():
    """Every resample mean is a convex combination of the observed values, so the
    interval cannot reach past them. This is what keeps success-rate CIs inside [0, 1]
    without clipping."""
    rng = np.random.default_rng(0)
    for _ in range(200):
        n = int(rng.integers(2, 11))
        values = rng.uniform(0.0, 1.0, n)
        ci = bootstrap_ci(values)
        assert values.min() <= ci.lo <= ci.hi <= values.max()


def test_success_rate_ci_stays_within_unit_interval_near_ceiling():
    """Near-ceiling success rates are the case where a t-interval overflows 1.0."""
    rng = np.random.default_rng(7)
    for _ in range(200):
        values = np.clip(1.0 - rng.exponential(0.02, 5), 0.0, 1.0)
        ci = bootstrap_ci(values)
        assert 0.0 <= ci.lo <= ci.hi <= 1.0


def test_episode_length_ci_stays_non_negative():
    rng = np.random.default_rng(3)
    values = rng.uniform(0.0, 5.0, 5)
    ci = bootstrap_ci(values)
    assert ci.lo >= 0.0


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------


def test_ci_is_deterministic_across_calls():
    values = np.array([0.91, 0.88, 0.95, 0.90, 0.93])
    assert bootstrap_ci(values) == bootstrap_ci(values)


def test_seed_is_plumbed_through():
    """Confirms the `seed` argument actually reaches the resampler, so the default seed
    is what pins published intervals.

    Uses n=10 deliberately: at n=5 there are only 126 distinct resample multisets, so
    two seeds often land on the same discrete quantile and the endpoints coincide by
    chance rather than because the seed was ignored.
    """
    rng = np.random.default_rng(2)
    values = rng.normal(0.5, 0.1, 10)
    a, b = bootstrap_ci(values, seed=0), bootstrap_ci(values, seed=1)
    assert (a.lo, a.hi) != (b.lo, b.hi)


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


def test_identical_seeds_flagged_degenerate():
    """A saturated task where every seed scores identically gives a zero-width interval,
    which is overconfident rather than precise and must be flagged."""
    ci = bootstrap_ci(np.ones(5))
    assert ci.degenerate
    assert ci.lo == ci.hi == 1.0
    assert "degenerate" in format_ci(ci)


def test_single_seed_has_no_interval():
    ci = bootstrap_ci([0.5])
    assert ci.n == 1
    assert np.isnan(ci.lo) and np.isnan(ci.hi)
    assert not ci.degenerate


def test_empty_input():
    ci = bootstrap_ci([])
    assert ci.n == 0
    assert np.isnan(ci.mean)
    assert format_ci(ci) == "n/a"


def test_nans_are_dropped():
    ci = bootstrap_ci([0.5, np.nan, 0.7, 0.6])
    assert ci.n == 3  # noqa: PLR2004
    assert ci.mean == pytest.approx(0.6)


def test_ci_brackets_the_mean():
    rng = np.random.default_rng(11)
    for _ in range(100):
        values = rng.normal(0.5, 0.1, 10)
        ci = bootstrap_ci(values)
        assert ci.lo <= ci.mean <= ci.hi


def test_more_seeds_tighten_the_interval():
    """Sanity check that the interval narrows with n, i.e. it is measuring the precision
    of the mean rather than the spread of the seeds."""
    rng = np.random.default_rng(5)
    narrow = bootstrap_ci(rng.normal(0.5, 0.1, 40)).half_width
    wide = bootstrap_ci(rng.normal(0.5, 0.1, 5)).half_width
    assert narrow < wide


# ---------------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------------


def test_format_ci_scales_to_percent():
    ci = Interval(mean=0.9965, lo=0.994, hi=0.998, n=5, degenerate=False)
    assert format_ci(ci, scale=100.0, precision=2) == "99.65 [99.40, 99.80]"
