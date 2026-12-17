"""Tests for the PredInstEvalWrapper."""

import equinox as eqx
import jax
import jax.numpy as jnp

from platoltl.alg.common.samplers.eval_sampler import (
    PrecomputedEvalSampler,
    RandomEvalSampler,
)
from platoltl.alg.common.samplers.reset_sampler import DefaultResetSampler
from platoltl.alg.common.wrappers.pred_inst_eval_wrapper import (
    PredInstEvalState,
    PredInstEvalWrapper,
)
from platoltl.environments.environment import ResetOptions
from platoltl.environments.rgb_zone_env.rgb_zone_env import EnvParams, EnvState
from platoltl.environments.wrappers.auto_reset_wrapper import (
    AutoResetWrapper,
    ResetStrategy,
)
from platoltl.environments.wrappers.vectorize_wrapper import VectorizeWrapper
from test.conftest import rgb_zone_pipeline

env, env_params, pred_inst_sampler = rgb_zone_pipeline()
num_episodes = 8

reset_sampler = DefaultResetSampler[EnvState, EnvParams, ResetOptions](
    num_samples=1, env=env, env_params=env_params
)

# RGBZone has no world bits, so the one region a formula could name is the empty vector -- the
# shape `formula_world_subcubes` returns for six of the seven environments.
UNCONSTRAINED = jnp.zeros((1, env.alphabet.num_world_bits), dtype=bool)


def test_pred_inst_eval_wrapper():
    key = jax.random.key(0)
    key, subkey = jax.random.split(key)

    eval_sampler = PrecomputedEvalSampler[EnvState](
        source_sampler=RandomEvalSampler[EnvState, EnvParams, ResetOptions](
            pred_inst_sampler=pred_inst_sampler,
            reset_sampler=reset_sampler,
            world_care=UNCONSTRAINED,
            world_val=UNCONSTRAINED,
        ),
        key=subkey,
        num_samples=int(1e3),
    )

    wrapped = PredInstEvalWrapper(env, None)
    wrapped = AutoResetWrapper(
        wrapped,
        reset_strategy=ResetStrategy.FULL_NO_STATE,
        auto_reset_options=None,
    )
    wrapped = VectorizeWrapper(wrapped)

    wrapped = eqx.tree_at(
        lambda e: e.sampler,
        wrapped,
        eval_sampler,
        is_leaf=lambda x: x is None,
    )

    key, reset_key = jax.random.split(key)
    reset_keys = jax.random.split(reset_key, num_episodes)

    indices = jnp.arange(num_episodes, dtype=jnp.int32)
    initial_state = PredInstEvalState(
        state=None,  # type: ignore
        pred_inst_idx=indices,
        pred_inst_params=None,  # type: ignore
    )

    env_state, obsv = wrapped.reset(reset_keys, initial_state, env_params, None)

    assert env_state.pred_inst_params is not None
    assert env_state.state.pred_inst_params is not None
    # Each episode gets its own parameters: the leading axis of every leaf of the predicate-keyed
    # tuple is the episode axis.
    leaves = jax.tree.leaves(env_state.pred_inst_params)
    assert leaves
    assert all(leaf.shape[0] == num_episodes for leaf in leaves)
