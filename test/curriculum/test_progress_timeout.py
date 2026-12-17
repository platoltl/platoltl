"""`EnvParams.progress_timeout`: truncation after N steps without task progress.

Training reads progress off the reach-avoid sequence (`PredInstCurriculumWrapper`), evaluation off
the LDBA (`LDBAWrapper`). Both truncate rather than terminate, and the step-cap wrappers above them
must pass that truncation on instead of overwriting it with their own.
"""

import dataclasses

import equinox as eqx
import jax
import jax.numpy as jnp
import pytest

from platoltl.alg.common.samplers.goal import ReachAvoidGoal
from platoltl.alg.common.wrappers.ldba_wrapper import LDBAWrapper, LDBAWrapperState
from platoltl.alg.common.wrappers.pred_inst_curriculum_wrapper import (
    PredInstCurriculumState,
    PredInstCurriculumWrapper,
)
from platoltl.environments.environment import Environment
from platoltl.environments.wrappers.auto_reset_wrapper import (
    AutoResetState,
    AutoResetWrapper,
    ResetStrategy,
)
from platoltl.environments.wrappers.time_limit_wrapper import (
    TimeLimitState,
    TimeLimitWrapper,
)
from platoltl.ltl.automata.jax_ldba import JaxLDBA
from test.conftest import declare_new_env_class_traced, make_shipped_env
from test.curriculum.test_wrapper_shaping import _seq

TIMEOUT = 3
UNREACHABLE = 10_000  # matches no assignment index


class _Curriculum(eqx.Module):
    """Enough of a curriculum for `step` to read a stage threshold."""

    def threshold(self, stage_idx: jax.Array) -> jax.Array:  # noqa: ARG002
        return jnp.float32(0.95)


@pytest.fixture(autouse=True)
def _fresh_step_trace():
    # Each test steps a distinct static configuration (timeout, wrapper stack), so each traces anew.
    declare_new_env_class_traced(Environment.step)


@pytest.fixture(scope="module")
def env_and_params():
    declare_new_env_class_traced(Environment.reset)
    return make_shipped_env("PosesEnv")


def _action(env, params):
    return (jnp.zeros(env.action_space(params).shape), jnp.array(0, dtype=jnp.int32))


def _curriculum_state(env, params, first_reach, stalled_for):
    """A two-step sequence whose first reach set is `first_reach`, `stalled_for` steps idle."""
    env_state, _ = env.reset(jax.random.key(0), None, params)
    seq = eqx.tree_at(
        lambda q: q.reach,
        _seq(),
        jnp.array([[first_reach], [UNREACHABLE]], dtype=jnp.int32),
    )
    n = len(env.alphabet.predicates)
    return PredInstCurriculumState(
        state=TimeLimitState(state=env_state, timestep=jnp.array(0, dtype=jnp.int32)),
        goal=ReachAvoidGoal(pred_inst_params=env_state.pred_inst_params, seq=seq),
        curriculum_stage=jnp.zeros((), dtype=jnp.int32),
        adopted_stage=jnp.zeros((), dtype=jnp.int32),
        curriculum_frontier=jnp.zeros((), dtype=jnp.int32),
        final_stage_passes=jnp.zeros((), dtype=jnp.int32),
        last_returns=jnp.zeros((1,)),
        last_raw_returns=jnp.zeros((1,)),
        returns_index=jnp.zeros((), dtype=jnp.int32),
        current_stage_episodes=jnp.zeros((), dtype=jnp.int32),
        contributed_at_frontier=jnp.zeros((), dtype=jnp.bool),
        episode_reward_so_far=jnp.zeros(()),
        episode_sparse_reward_so_far=jnp.zeros(()),
        steps_since_progress=jnp.array(stalled_for, dtype=jnp.int32),
        kappa=jnp.ones((n,)),
        g_tilde=jnp.ones((n,)),
        g_tilde_set=jnp.zeros((n,), dtype=jnp.bool),
        obs=env.compute_obs(env_state, params),
        propositions=env.compute_propositions(env_state, params),
        info={},
    )


def _current_assignment(env, params):
    env_state, _ = env.reset(jax.random.key(0), None, params)
    return int(env.map_assignment_to_index(env.compute_propositions(env_state, params)))


def _curriculum_step(env, params, first_reach, stalled_for):
    wrapper = PredInstCurriculumWrapper(
        TimeLimitWrapper(env), curriculum=_Curriculum(), pooled_window=1
    )
    state = _curriculum_state(env, params, first_reach, stalled_for)
    return wrapper.step(jax.random.key(1), state, _action(env, params), params)


@pytest.mark.parametrize("timeout", [None, TIMEOUT])
def test_curriculum_stall_counts_and_truncates_at_the_timeout(env_and_params, timeout):
    env, params = env_and_params
    params = dataclasses.replace(params, progress_timeout=timeout)
    transition = _curriculum_step(env, params, UNREACHABLE, TIMEOUT - 1)

    assert int(transition.state.steps_since_progress) == TIMEOUT
    assert not bool(transition.terminated)
    assert bool(transition.truncated) == (timeout is not None)
    # The curriculum's evidence sees the ending, as a timeout.
    assert bool(transition.info["curriculum_episode_done"]) == (timeout is not None)
    assert float(transition.info["signed_outcome"]) == 0.0


def test_curriculum_progress_resets_the_clock(env_and_params):
    env, params = env_and_params
    params = dataclasses.replace(params, progress_timeout=TIMEOUT)
    reach = _current_assignment(env, params)
    transition = _curriculum_step(env, params, reach, TIMEOUT - 1)

    assert int(transition.state.goal.seq.reach[0, 0]) == UNREACHABLE, (
        "sequence did not advance"
    )
    assert int(transition.state.steps_since_progress) == 0
    assert not bool(transition.truncated)
    assert not bool(transition.terminated)


def test_autoreset_keeps_an_inner_truncation(env_and_params):
    """The step-cap wrapper above the curriculum ORs its cap into the inner flag."""
    env, params = env_and_params
    params = dataclasses.replace(params, progress_timeout=TIMEOUT)
    curriculum = PredInstCurriculumWrapper(
        TimeLimitWrapper(env), curriculum=_Curriculum(), pooled_window=1
    )
    wrapper = AutoResetWrapper(curriculum, reset_strategy=ResetStrategy.INITIAL)
    inner = _curriculum_state(env, params, UNREACHABLE, TIMEOUT - 1)
    # Any sequence observation will do as the reset target; the select needs one of that shape.
    obs = curriculum.step(
        jax.random.key(2), inner, _action(env, params), params
    ).observation
    state = AutoResetState(
        state=inner,
        timestep=jnp.array(0, dtype=jnp.int32),
        initial_state=inner,
        initial_obs=obs,
    )
    transition = wrapper.step(jax.random.key(1), state, _action(env, params), params)
    assert bool(transition.truncated)


def _ldba(env, moves: bool) -> JaxLDBA:
    """Two states; every assignment either stays in state 0 or moves to state 1."""
    num_assignments = len(env.assignments)
    target = 1 if moves else 0
    transitions = jnp.full((2, num_assignments + 1), target, dtype=jnp.int32)
    transitions = transitions.at[1].set(1)
    return JaxLDBA(
        num_states=jnp.array(2, dtype=jnp.int32),
        initial_state=jnp.array(0, dtype=jnp.int32),
        transitions=transitions,
        accepting=jnp.zeros((2, num_assignments), dtype=jnp.bool),
        sink_states=jnp.zeros((2,), dtype=jnp.bool),
        finite=jnp.array(False),
    )


def _ldba_step(env, params, moves, stalled_for):
    env_state, obs = env.reset(jax.random.key(0), None, params)
    state = LDBAWrapperState(
        state=env_state,
        ldba=_ldba(env, moves),
        state_to_seqs=None,
        ldba_state=jnp.array(0, dtype=jnp.int32),
        ldba_state_clean=jnp.array(0, dtype=jnp.int32),
        steps_since_progress=jnp.array(stalled_for, dtype=jnp.int32),
        obs=obs,
        propositions=env.compute_propositions(env_state, params),
        info={},
    )
    wrapper = TimeLimitWrapper(LDBAWrapper(env))
    state = TimeLimitState(state=state, timestep=jnp.array(0, dtype=jnp.int32))
    return wrapper.step(jax.random.key(1), state, _action(env, params), params)


@pytest.mark.parametrize("timeout", [None, TIMEOUT])
def test_ldba_stall_truncates_through_the_time_limit(env_and_params, timeout):
    env, params = env_and_params
    params = dataclasses.replace(params, progress_timeout=timeout)
    transition = _ldba_step(env, params, moves=False, stalled_for=TIMEOUT - 1)

    assert int(transition.state.state.steps_since_progress) == TIMEOUT
    assert bool(transition.truncated) == (timeout is not None)


def test_ldba_state_change_resets_the_clock(env_and_params):
    env, params = env_and_params
    params = dataclasses.replace(params, progress_timeout=TIMEOUT)
    transition = _ldba_step(env, params, moves=True, stalled_for=TIMEOUT - 1)

    assert int(transition.state.state.ldba_state) == 1
    assert int(transition.state.state.steps_since_progress) == 0
    assert not bool(transition.truncated)
