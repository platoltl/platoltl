"""Breaking the episode phase-lock a synchronised initial reset leaves behind."""

import equinox as eqx
import jax
import jax.numpy as jnp

from platoltl.environments.wrappers.auto_reset_wrapper import AutoResetState
from platoltl.environments.wrappers.time_limit_wrapper import TimeLimitState
from platoltl.rl.episode_stagger import stagger_initial_episodes

NUM_ENVS = 64
MAX_STEPS = 1000


class _Raw(eqx.Module):
    """Stands in for a base environment state, which carries no step counter."""

    x: jax.Array


def _stack() -> AutoResetState:
    inner = TimeLimitState(
        state=_Raw(x=jnp.zeros((NUM_ENVS,))),
        timestep=jnp.zeros((NUM_ENVS,), dtype=jnp.int32),
    )
    return AutoResetState(
        state=inner,
        timestep=jnp.zeros((NUM_ENVS,), dtype=jnp.int32),
        initial_state=inner,
        initial_obs=None,
    )


def test_every_counting_level_is_offset_by_the_same_draw() -> None:
    """The two levels each truncate against `max_steps_in_episode`, so they must agree."""
    out = stagger_initial_episodes(_stack(), jax.random.key(0), MAX_STEPS)
    assert jnp.array_equal(out.timestep, out.state.timestep)
    assert int(jnp.min(out.timestep)) >= 0
    assert int(jnp.max(out.timestep)) < MAX_STEPS
    assert len(jnp.unique(out.timestep)) > NUM_ENVS // 2, "the pool is still in phase"


def test_the_state_autoreset_returns_to_is_left_at_zero() -> None:
    """`AutoResetState.initial_state` is reset *to*, so an offset there would shorten every
    episode, not just the first."""
    out = stagger_initial_episodes(_stack(), jax.random.key(0), MAX_STEPS)
    assert int(jnp.max(out.initial_state.timestep)) == 0


class _Stalled(TimeLimitState):
    """A level carrying a progress clock as well as a step counter."""

    steps_since_progress: jax.Array


def test_a_progress_clock_is_offset_below_its_timeout() -> None:
    stall_timeout = 20
    stack = _stack()
    stalled = _Stalled(
        state=stack.state.state,
        timestep=stack.state.timestep,
        steps_since_progress=jnp.zeros((NUM_ENVS,), dtype=jnp.int32),
    )
    stack = eqx.tree_at(lambda s: s.state, stack, stalled)
    out = stagger_initial_episodes(stack, jax.random.key(0), MAX_STEPS, stall_timeout)
    clock = out.state.steps_since_progress
    assert int(jnp.max(clock)) < stall_timeout
    assert len(jnp.unique(clock)) > stall_timeout // 2, "the pool is still in phase"
    off = stagger_initial_episodes(stack, jax.random.key(0), MAX_STEPS)
    assert int(jnp.max(off.state.steps_since_progress)) == 0
    assert jnp.array_equal(off.timestep, out.timestep), "the step-cap draw moved"
