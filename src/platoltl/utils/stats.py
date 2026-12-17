"""Interval estimates for reported results.

Every reported error bar in this project is a 95% BCa bootstrap confidence interval
over seeds. The seed is the unit of resampling: one policy per seed is evaluated on the
whole formula set, so formulas are *not* independent replicates and must never be
resampled (doing so would shrink intervals by ~sqrt(num_formulas) for free).

Two properties are relied upon elsewhere and are enforced here rather than left to the
caller:

* The method is pinned to BCa/percentile. Both are quantiles of the bootstrap
  distribution of the mean, and every resample mean is a convex combination of the
  observed values, so the interval can never leave ``[min(values), max(values)]``. For
  success rates that means it stays in [0, 1], and for episode lengths in
  [0, max_steps_in_episode], with no clipping. The ``basic`` (reverse-percentile) and
  studentized variants are ``2*theta - quantile`` and *do* escape those bounds, which is
  why the method is not a caller-supplied parameter.
* Resampling is deterministic, so a re-run reproduces published intervals exactly.

Caveat worth remembering when reading these intervals: the same convexity that keeps the
interval in range also makes it too short at small n. Measured coverage of a nominal-95%
interval is ~85% at n=5 and ~89% at n=10. Final results use 10 seeds for that reason.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from scipy import stats

#: Resamples per interval. Large enough that the Monte-Carlo error on the endpoints is
#: negligible relative to the sampling error at n=5..10.
N_RESAMPLES = 10_000

#: Fixed RNG seed so published intervals are reproducible.
BOOTSTRAP_SEED = 0

CONFIDENCE_LEVEL = 0.95


class Interval(NamedTuple):
    """A point estimate with a confidence interval.

    ``degenerate`` marks the case where every seed returned an identical value, so the
    bootstrap distribution is a point mass and ``lo == hi == mean``. Such an interval is
    maximally overconfident rather than precise, and callers should surface it
    rather than print it as if it were a real interval.
    """

    mean: float
    lo: float
    hi: float
    n: int
    degenerate: bool

    @property
    def half_width(self) -> float:
        return (self.hi - self.lo) / 2.0


def bootstrap_ci(
    values,
    *,
    confidence_level: float = CONFIDENCE_LEVEL,
    n_resamples: int = N_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> Interval:
    """95% BCa bootstrap CI for the mean of per-seed values.

    Args:
        values: one scalar per seed. NaNs are dropped.
        confidence_level: nominal coverage.
        n_resamples: bootstrap resamples.
        seed: RNG seed; fixed by default so intervals are reproducible.

    Returns:
        An `Interval`. With fewer than two non-NaN values the interval is NaN, since a
        single observation carries no information about the spread across seeds.
    """
    arr = np.asarray(values, dtype=float).ravel()
    arr = arr[~np.isnan(arr)]
    n = int(arr.size)

    if n == 0:
        return Interval(float("nan"), float("nan"), float("nan"), 0, False)

    mean = float(arr.mean())

    if n == 1:
        return Interval(mean, float("nan"), float("nan"), 1, False)

    # A point-mass bootstrap distribution: BCa's acceleration term is 0/0 here, so short
    # -circuit rather than letting scipy emit a warning and return NaNs.
    if np.ptp(arr) == 0.0:
        return Interval(mean, mean, mean, n, True)

    result = stats.bootstrap(
        (arr,),
        np.mean,
        n_resamples=n_resamples,
        confidence_level=confidence_level,
        method="BCa",
        random_state=np.random.default_rng(seed),
    )
    lo = float(result.confidence_interval.low)
    hi = float(result.confidence_interval.high)

    # Convexity guarantees this; assert so a future method change cannot silently start
    # producing out-of-range error bars (e.g. a success rate CI reaching above 1.0).
    obs_lo, obs_hi = float(arr.min()), float(arr.max())
    tol = 1e-9 * max(1.0, abs(obs_hi))
    assert obs_lo - tol <= lo <= hi <= obs_hi + tol, (
        f"bootstrap CI [{lo}, {hi}] escaped the observed range [{obs_lo}, {obs_hi}]"
    )

    return Interval(mean, lo, hi, n, False)


def format_ci(interval: Interval, *, scale: float = 1.0, precision: int = 3) -> str:
    """Render an interval as ``mean [lo, hi]``.

    `scale` multiplies all three values, e.g. 100.0 to show a success rate as a
    percentage. Degenerate intervals are marked so a zero-width bar is not mistaken for
    a precise one.
    """
    if interval.n == 0:
        return "n/a"
    mean = interval.mean * scale
    if np.isnan(interval.lo):
        return f"{mean:.{precision}f} [n={interval.n}]"
    lo, hi = interval.lo * scale, interval.hi * scale
    suffix = " (degenerate)" if interval.degenerate else ""
    return f"{mean:.{precision}f} [{lo:.{precision}f}, {hi:.{precision}f}]{suffix}"
