"""Which endings the curriculum reports to its advancement decision.

The frontier advances when 95% of the last N episodes drawn at it reached the task's end. It has
to be told about every ending an episode can have, or the rate it measures is conditioned on the
endings it does see: an environment that mostly terminates itself — a fall, a crash, leaving the
world — would report only the handful of task-decided outcomes and climb the ladder on a policy
that almost never finishes.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import pytest

from platoltl.alg.common.samplers.goal import ReachAvoidGoal
from platoltl.alg.common.wrappers.pred_inst_curriculum_wrapper import (
    PredInstCurriculumState,
    PredInstCurriculumWrapper,
)
from platoltl.environments.environment import Environment
from platoltl.environments.wrappers.time_limit_wrapper import (
    TimeLimitState,
    TimeLimitWrapper,
)
from test.conftest import declare_new_env_class_traced, make_shipped_env
from test.curriculum.test_wrapper_shaping import _seq

POOLED_WINDOW = 8


class _Curriculum(eqx.Module):
    """Enough of a curriculum for `step` to read a stage threshold."""

    def threshold(self, stage_idx: jax.Array) -> jax.Array:  # noqa: ARG002
        return jnp.float32(0.95)


@pytest.fixture(scope="module")
def env_and_params():
    declare_new_env_class_traced(Environment.reset)
    return make_shipped_env("PosesEnv")


def _out_of_world_step(env, params, reach=1, avoid=-1):
    """One step from a state the environment terminates on. The agent satisfies only assignment 0,
    so by default the task is neither won nor lost; `reach=0` wins it, `avoid=0` loses it."""
    inner = TimeLimitWrapper(env)
    wrapper = PredInstCurriculumWrapper(
        inner, curriculum=_Curriculum(), pooled_window=POOLED_WINDOW
    )

    # An out-of-world agent satisfies no proposition, which is assignment 0.
    seq = eqx.tree_at(
        lambda q: (q.reach, q.avoid),
        _seq(),
        (
            jnp.array([[reach], [-1]], dtype=jnp.int32),
            jnp.array([[avoid], [-1]], dtype=jnp.int32),
        ),
    )
    env_state, _ = env.reset(jax.random.key(0), None, params)
    env_state = eqx.tree_at(
        lambda s: s.positions,
        env_state,
        jnp.full_like(env_state.positions, 1e3),
    )

    n = len(env.alphabet.predicates)
    state = PredInstCurriculumState(
        state=TimeLimitState(state=env_state, timestep=jnp.array(0, dtype=jnp.int32)),
        goal=ReachAvoidGoal(pred_inst_params=env_state.pred_inst_params, seq=seq),
        curriculum_stage=jnp.zeros((), dtype=jnp.int32),
        adopted_stage=jnp.zeros((), dtype=jnp.int32),
        curriculum_frontier=jnp.zeros((), dtype=jnp.int32),
        final_stage_passes=jnp.zeros((), dtype=jnp.int32),
        last_returns=jnp.zeros((POOLED_WINDOW,)),
        last_raw_returns=jnp.zeros((POOLED_WINDOW,)),
        returns_index=jnp.zeros((), dtype=jnp.int32),
        current_stage_episodes=jnp.zeros((), dtype=jnp.int32),
        contributed_at_frontier=jnp.zeros((), dtype=jnp.bool),
        episode_reward_so_far=jnp.ones(()),
        episode_sparse_reward_so_far=jnp.ones(()),
        steps_since_progress=jnp.zeros((), dtype=jnp.int32),
        kappa=jnp.ones((n,)),
        g_tilde=jnp.ones((n,)),
        g_tilde_set=jnp.zeros((n,), dtype=jnp.bool),
        obs=env.compute_obs(env_state, params),
        propositions=env.compute_propositions(env_state, params),
        info={},
    )
    action = (jnp.zeros(env.action_space(params).shape), jnp.array(0, dtype=jnp.int32))
    return wrapper.step(jax.random.key(1), state, action, params)


def test_an_environment_termination_counts_as_a_failed_episode(env_and_params) -> None:
    """It is reported as an ending, and as a failure rather than a success."""
    env, params = env_and_params
    transition = _out_of_world_step(env, params)

    assert bool(transition.terminated)
    assert bool(transition.info["curriculum_episode_done"])
    assert int(transition.info["curriculum_episode_stage"]) == 0
    assert float(transition.info["signed_outcome"]) != 1.0


def test_an_environment_termination_closes_the_return_accumulator(
    env_and_params,
) -> None:
    """The episode's accumulated reward is surfaced and the accumulator reset, as at any ending."""
    env, params = env_and_params
    transition = _out_of_world_step(env, params)

    assert float(transition.state.episode_reward_so_far) == 0.0
    assert float(transition.info["episode_return"]) == pytest.approx(1.0)


def test_an_environment_termination_voids_a_success_on_the_same_step(
    env_and_params,
) -> None:
    """Eval counts such an episode as a crash, so training pays it nothing."""
    env, params = env_and_params
    transition = _out_of_world_step(env, params, reach=0)

    assert bool(transition.terminated)
    assert float(transition.info["signed_outcome"]) == 0.0
    assert float(transition.reward) == 0.0


def test_an_environment_termination_keeps_a_violation_on_the_same_step(
    env_and_params,
) -> None:
    env, params = env_and_params
    transition = _out_of_world_step(env, params, avoid=0)

    assert float(transition.info["signed_outcome"]) == -1.0
    assert float(transition.reward) == -1.0
