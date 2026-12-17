"""The pooled advancement decision made between rollouts.

Two properties carry the design. The frontier must move on evidence gathered *at* the frontier,
independently of how many environments the batch is split into — that is the whole reason the
window is pooled. And environments must reach a new rung one at a time, so successive batches are
drawn from nearly the same task distribution.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import pytest

from platoltl.rl.curriculum_progress import report_progress, update_curriculum_progress

WINDOW = 8


class _State(eqx.Module):
    """The curriculum fields of a wrapper state, with the batch axis the vectoriser adds."""

    curriculum_frontier: jax.Array
    final_stage_passes: jax.Array
    adopted_stage: jax.Array
    last_returns: jax.Array
    last_raw_returns: jax.Array
    returns_index: jax.Array
    current_stage_episodes: jax.Array
    contributed_at_frontier: jax.Array


def _state(
    *, frontier: int, adopted: list[int], seen: int = 0, passes: int = 0
) -> _State:
    envs = len(adopted)
    return _State(
        curriculum_frontier=jnp.full((envs,), frontier, dtype=jnp.int32),
        final_stage_passes=jnp.full((envs,), passes, dtype=jnp.int32),
        adopted_stage=jnp.array(adopted, dtype=jnp.int32),
        last_returns=jnp.zeros((envs, WINDOW)),
        last_raw_returns=jnp.zeros((envs, WINDOW)),
        returns_index=jnp.zeros((envs,), dtype=jnp.int32),
        current_stage_episodes=jnp.full((envs,), seen, dtype=jnp.int32),
        contributed_at_frontier=jnp.zeros((envs,), dtype=jnp.bool),
    )


def _info(
    episodes: list[list[tuple[int, float] | None]], threshold: float = 0.95
) -> dict:
    """One rollout's samples. `episodes[t][e]` is `(stage, signed outcome)`, or None for no ending."""
    done = jnp.array([[ep is not None for ep in row] for row in episodes])
    stage = jnp.array(
        [[0 if ep is None else ep[0] for ep in row] for row in episodes],
        dtype=jnp.int32,
    )
    signed = jnp.array(
        [[0.0 if ep is None else ep[1] for ep in row] for row in episodes]
    )
    return {
        "curriculum_episode_done": done,
        "curriculum_episode_stage": stage,
        "curriculum_frontier_threshold": jnp.full(done.shape, threshold),
        "signed_outcome": signed,
    }


def _run(
    state: _State,
    info: dict,
    *,
    adopt: float = 0.0,
    min_coverage: float = 0.0,
    final_threshold: float | None = None,
) -> _State:
    return update_curriculum_progress(
        state,
        info,
        jax.random.key(0),
        adopt=adopt,
        min_coverage=min_coverage,
        final_threshold=final_threshold,
    )


def _rollout(outcomes: list[float], stage: int = 0) -> dict:
    """A single environment ending one episode per step, at `stage`."""
    return _info([[(stage, o)] for o in outcomes])


def test_a_cleared_threshold_advances_the_frontier_by_one() -> None:
    out = _run(
        _state(frontier=0, adopted=[0]), _rollout([1.0] * WINDOW), final_threshold=0.5
    )
    assert int(out.curriculum_frontier[0]) == 1
    assert int(out.final_stage_passes[0]) == 0


def test_the_evidence_window_is_cleared_when_the_frontier_moves() -> None:
    """The new rung is judged on its own episodes, not on the ones that cleared the last."""
    out = _run(_state(frontier=0, adopted=[0]), _rollout([1.0] * WINDOW))
    assert float(jnp.sum(out.last_returns)) == 0.0
    assert int(out.returns_index[0]) == 0
    assert int(out.current_stage_episodes[0]) == 0


def test_a_partly_filled_window_holds_the_frontier() -> None:
    """A handful of successes is not evidence, however well they went. The unwritten slots hold
    zeros, so a window short of full would also score its missing episodes as failures."""
    out = _run(_state(frontier=0, adopted=[0]), _rollout([1.0] * 4))
    assert int(out.curriculum_frontier[0]) == 0
    assert int(out.current_stage_episodes[0]) == 4


def test_episodes_drawn_below_the_frontier_are_not_counted() -> None:
    """A lagging environment's successes say nothing about the rung the frontier is at."""
    out = _run(_state(frontier=1, adopted=[0]), _rollout([1.0] * WINDOW, stage=0))
    assert int(out.curriculum_frontier[0]) == 1
    assert int(out.current_stage_episodes[0]) == 0


def test_a_final_stage_never_advances() -> None:
    """An infinite threshold is what marks the top of the ladder."""
    info = _info([[(0, 1.0)] for _ in range(WINDOW)], threshold=float("inf"))
    out = _run(_state(frontier=0, adopted=[0]), info)
    assert int(out.curriculum_frontier[0]) == 0
    assert int(out.final_stage_passes[0]) == 0


def test_a_final_stage_pass_counts_and_clears_the_evidence_without_advancing() -> None:
    info = _info([[(0, 1.0)] for _ in range(WINDOW)], threshold=float("inf"))
    out = _run(
        _state(frontier=0, adopted=[0], passes=2),
        info,
        min_coverage=1.0,
        final_threshold=0.95,
    )
    assert int(out.curriculum_frontier[0]) == 0
    assert int(out.final_stage_passes[0]) == 3
    assert float(jnp.sum(out.last_returns)) == 0.0
    assert int(out.current_stage_episodes[0]) == 0
    assert not bool(out.contributed_at_frontier[0])


def test_a_final_stage_window_below_its_threshold_does_not_count() -> None:
    info = _info(
        [[(0, 1.0)] for _ in range(WINDOW - 1)] + [[(0, 0.0)]], threshold=float("inf")
    )
    out = _run(_state(frontier=0, adopted=[0]), info, final_threshold=0.95)
    assert int(out.final_stage_passes[0]) == 0
    assert int(out.current_stage_episodes[0]) == WINDOW


def test_a_rollout_longer_than_the_window_keeps_its_most_recent_episodes() -> None:
    """The window is the last N episodes, so an early run of failures must fall out of it."""
    recovered = _run(
        _state(frontier=0, adopted=[0]), _rollout([0.0] * WINDOW + [1.0] * WINDOW)
    )
    lapsed = _run(
        _state(frontier=0, adopted=[0]), _rollout([1.0] * WINDOW + [0.0] * WINDOW)
    )
    assert int(recovered.curriculum_frontier[0]) == 1
    assert int(lapsed.curriculum_frontier[0]) == 0


def test_the_pooled_decision_is_independent_of_how_the_batch_is_split() -> None:
    """The same episodes advance the frontier whether they come from 1 environment or 8."""
    wide = _run(_state(frontier=0, adopted=[0] * WINDOW), _info([[(0, 1.0)] * WINDOW]))
    narrow = _run(_state(frontier=0, adopted=[0]), _rollout([1.0] * WINDOW))
    assert int(wide.curriculum_frontier[0]) == int(narrow.curriculum_frontier[0]) == 1


def test_only_environments_behind_the_frontier_migrate_and_only_by_one_rung() -> None:
    out = _run(
        _state(frontier=2, adopted=[0, 1, 2]), _info([[None, None, None]]), adopt=1.0
    )
    assert out.adopted_stage.tolist() == [1, 2, 2]


def test_a_zero_adoption_rate_leaves_every_environment_where_it_is() -> None:
    out = _run(
        _state(frontier=2, adopted=[0, 1, 2]), _info([[None, None, None]]), adopt=0.0
    )
    assert out.adopted_stage.tolist() == [0, 1, 2]


def test_a_rung_opened_by_this_call_is_adopted_no_earlier_than_the_next() -> None:
    """Migration is resolved against the frontier the rollout was collected under."""
    out = _run(_state(frontier=0, adopted=[0]), _rollout([1.0] * WINDOW), adopt=1.0)
    assert int(out.curriculum_frontier[0]) == 1
    assert int(out.adopted_stage[0]) == 0


def test_the_frontier_is_reported_one_based_and_the_samples_are_consumed() -> None:
    """`LogWrapper` reports `curriculum_stage` one-based; the frontier has to agree with it."""
    info, metrics = report_progress(
        _info([[(0, 1.0)]]), {}, _state(frontier=3, adopted=[3])
    )
    assert float(metrics["curriculum_frontier"]) == 4.0
    assert "curriculum_episode_stage" not in info
    assert "signed_outcome" in info


def test_final_stage_passes_report_as_a_fraction_of_a_stage_capped_at_one() -> None:
    for passes, expected in [(0, 5.0), (3, 5.3), (10, 6.0), (14, 6.0)]:
        _, metrics = report_progress(
            {"curriculum_episode_stage": jnp.zeros((1,))},
            {},
            _state(frontier=4, adopted=[4], passes=passes),
            final_stage_steps=10,
        )
        assert float(metrics["curriculum_frontier"]) == pytest.approx(expected)


def test_the_frontier_waits_until_most_environments_have_reported() -> None:
    """One busy environment is not the population: successes arrive first because they are short,
    so a window filled before the rest report is a sample of the rung's successes."""
    busy = [[(0, 1.0), None, None, None] for _ in range(WINDOW)]
    out = _run(_state(frontier=0, adopted=[0] * 4), _info(busy), min_coverage=0.9)
    assert int(out.curriculum_frontier[0]) == 0
    assert [bool(c) for c in out.contributed_at_frontier] == [True, False, False, False]


def test_coverage_carries_across_rollouts_and_then_releases_the_frontier() -> None:
    state = _state(frontier=0, adopted=[0] * 4)
    state = _run(
        state,
        _info([[(0, 1.0), None, None, None] for _ in range(WINDOW)]),
        min_coverage=0.9,
    )
    assert int(state.curriculum_frontier[0]) == 0
    state = _run(state, _info([[None, (0, 1.0), (0, 1.0), (0, 1.0)]]), min_coverage=0.9)
    assert int(state.curriculum_frontier[0]) == 1


def test_coverage_is_cleared_when_the_frontier_moves() -> None:
    """A rung is covered by the environments that reported at it, so a new rung starts uncovered."""
    out = _run(
        _state(frontier=0, adopted=[0]), _rollout([1.0] * WINDOW), min_coverage=1.0
    )
    assert int(out.curriculum_frontier[0]) == 1
    assert not bool(out.contributed_at_frontier[0])
