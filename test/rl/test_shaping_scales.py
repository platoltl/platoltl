"""The two-level shaping scale: what g̃ and κ each promise.

g̃ is estimated once and then frozen, which is what keeps Φ a function of state rather than of
training history -- a scale that kept moving would cost PBRS its policy invariance. κ is the
dimensionless factor on top, centred at 1 and frozen on a rollout too thin to quantify.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import pytest

from platoltl.rl import shaping_scales


class FakeState(NamedTuple):
    kappa: jax.Array
    g_tilde: jax.Array
    g_tilde_set: jax.Array


def _state(num_envs: int = 4, num_pred: int = 2) -> FakeState:
    return FakeState(
        kappa=jnp.ones((num_envs, num_pred)),
        g_tilde=jnp.ones((num_envs, num_pred)),
        g_tilde_set=jnp.zeros((num_envs, num_pred), dtype=jnp.bool),
    )


def _update(state, g, pred_idx, **overrides):
    kwargs = {
        "quantile": 0.5,
        "ema_lambda": 1.0,
        "kappa_min": 0.01,
        "kappa_max": 100.0,
        "min_samples": 1,
    } | overrides
    return shaping_scales.update_shaping_scales(
        state, jnp.asarray(g), jnp.asarray(pred_idx), **kwargs
    )


def test_g_tilde_is_estimated_once_and_then_frozen() -> None:
    """It is the quantile of the first sufficient rollout; a later, larger one moves only κ."""
    state = _state()
    margins = [-2.0, -4.0, -6.0]
    pred_idx = [0, 0, 0]

    first = _update(state, margins, pred_idx)
    assert first.g_tilde[0, 0] == pytest.approx(4.0)
    assert bool(first.g_tilde_set[0, 0])
    # κ is the quantile of |g/g̃|, so a rollout that set g̃ from the same samples reads 1.
    assert first.kappa[0, 0] == pytest.approx(1.0)

    second = _update(first, [-20.0, -40.0, -60.0], pred_idx)
    assert second.g_tilde[0, 0] == pytest.approx(4.0)
    assert second.kappa[0, 0] == pytest.approx(10.0)


def test_satisfied_margins_are_not_pooled() -> None:
    """Only negative margins set the scale; a satisfied one would drag it towards the tolerance."""
    state = _state()
    updated = _update(state, [-4.0, 0.5, 1.0, 100.0], [0, 0, 0, 0])
    assert updated.g_tilde[0, 0] == pytest.approx(4.0)


def test_a_thin_rollout_freezes_both_levels() -> None:
    """Below `min_samples` the predicate keeps the scale it had rather than chasing noise."""
    state = _state()
    seeded = _update(state, [-2.0, -4.0, -6.0], [0, 0, 0], min_samples=3)
    thin = _update(seeded, [-100.0, -100.0, -100.0], [1, 1, 1], min_samples=3)

    assert thin.kappa[0, 0] == pytest.approx(seeded.kappa[0, 0])
    assert thin.g_tilde[0, 0] == pytest.approx(seeded.g_tilde[0, 0])
    # Predicate 1 saw enough of its own, so it is the one that moved.
    assert thin.g_tilde[0, 1] == pytest.approx(100.0)


def test_predicates_are_scaled_independently() -> None:
    """Each predicate gets its own divisor, which is what makes a min across them comparable."""
    state = _state()
    updated = _update(state, [-1.0, -1.0, -50.0, -50.0], [0, 0, 1, 1])
    assert updated.g_tilde[0, 0] == pytest.approx(1.0)
    assert updated.g_tilde[0, 1] == pytest.approx(50.0)


def test_kappa_is_clipped_and_smoothed_in_log_space() -> None:
    """Halving and doubling move κ by the same amount, and the clip bounds it either way."""
    state = _state()
    seeded = _update(state, [-1.0], [0])

    up = _update(seeded, [-4.0], [0], ema_lambda=0.5)
    down = _update(seeded, [-0.25], [0], ema_lambda=0.5)
    assert float(up.kappa[0, 0]) == pytest.approx(2.0)
    assert float(down.kappa[0, 0]) == pytest.approx(0.5)

    clipped = _update(seeded, [-1000.0], [0], kappa_max=3.0)
    assert float(clipped.kappa[0, 0]) == pytest.approx(3.0)


def test_calibrate_g_tilde_false_pins_g_tilde_and_kappa_absorbs_scale() -> None:
    """g̃ stays 1 and unestimated; κ reads the raw margin quantile, bounded by its clip."""
    state = _state()
    updated = _update(state, [-2.0, -4.0, -6.0], [0, 0, 0], calibrate_g_tilde=False)
    assert updated.g_tilde[0, 0] == pytest.approx(1.0)
    assert not bool(updated.g_tilde_set[0, 0])
    assert updated.kappa[0, 0] == pytest.approx(4.0)

    clipped = _update(state, [-200.0], [0], calibrate_g_tilde=False, kappa_max=10.0)
    assert clipped.kappa[0, 0] == pytest.approx(10.0)


def test_calibrate_kappa_false_pins_kappa_but_g_tilde_still_estimates() -> None:
    state = _state()
    updated = _update(state, [-20.0, -40.0, -60.0], [0, 0, 0], calibrate_kappa=False)
    assert updated.kappa[0, 0] == pytest.approx(1.0)
    assert updated.g_tilde[0, 0] == pytest.approx(40.0)
    assert bool(updated.g_tilde_set[0, 0])


def test_both_calibrations_off_is_a_no_op() -> None:
    state = _state()
    updated = _update(
        state, [-20.0], [0], calibrate_g_tilde=False, calibrate_kappa=False
    )
    assert updated is state


def test_every_environment_row_carries_the_same_scale() -> None:
    """The scale is global; rows differing would make Φ depend on which env a sample came from."""
    state = _state(num_envs=5)
    updated = _update(state, [-2.0, -8.0], [0, 0])
    for field in (updated.kappa, updated.g_tilde, updated.g_tilde_set):
        assert jnp.all(field == field[0])


def test_report_scales_is_inert_without_shaping_samples() -> None:
    """An unshaped run logs neither the samples nor the scales."""
    info = {"episode_return": jnp.zeros((2,))}
    out_info, out_metrics = shaping_scales.report_scales(info, {}, _state())
    assert out_info is info
    assert out_metrics == {}


def test_report_scales_trades_the_samples_for_one_metric_per_predicate() -> None:
    state = _state(num_pred=3)
    info = {
        "episode_return": jnp.zeros((2,)),
        "shaping_g": jnp.zeros((2, 3)),
        "shaping_pred_idx": jnp.zeros((2, 3), dtype=jnp.int32),
    }
    out_info, out_metrics = shaping_scales.report_scales(info, {"alpha": 1.0}, state)
    assert set(out_info) == {"episode_return"}
    assert set(out_metrics) == {
        "alpha",
        "shaping_scale_p0",
        "shaping_scale_p1",
        "shaping_scale_p2",
    }
