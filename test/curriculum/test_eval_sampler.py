"""Tests for the predicate-instance eval sampler."""

import jax
import jax.numpy as jnp

from platoltl.alg.common.samplers.eval_sampler import (
    PrecomputedEvalSampler,
    RandomEvalSampler,
)
from platoltl.alg.common.samplers.reset_sampler import DefaultResetSampler
from platoltl.environments.environment import Environment, ResetOptions
from platoltl.environments.rgb_zone_env.rgb_zone_env import EnvParams, EnvState
from test.conftest import declare_new_env_class_traced, rgb_zone_pipeline

# RGBZoneEnv is a new env class as far as this module is concerned, and other files sharing the
# worker may already have spent the process-wide `assert_max_traces` budget. Which files those are
# is `--dist loadfile`'s business, so without this the module passes or fails by worker assignment.
declare_new_env_class_traced(Environment.reset)
declare_new_env_class_traced(Environment.sample_reset)

env, env_params, pred_inst_sampler = rgb_zone_pipeline()

reset_sampler = DefaultResetSampler[EnvState, EnvParams, ResetOptions](
    num_samples=1, env=env, env_params=env_params
)

# RGBZone has no world bits, so the one region a formula could name is the empty vector -- the
# shape `formula_world_subcubes` returns for six of the seven environments.
UNCONSTRAINED = jnp.zeros((1, env.alphabet.num_world_bits), dtype=bool)


def test_eval_sampler():
    num_eval_samples = 100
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
        num_samples=num_eval_samples,
    )

    for _ in range(50):
        key, sample_key, env_key = jax.random.split(key, 3)

        env_states, pred_inst_params = eval_sampler.sample(sample_key)

        num_resets = jax.tree.leaves(env_states)[0].shape[0]
        assert num_resets > 0

        reset_idx = jax.random.randint(env_key, (), 0, num_resets)
        env_state = jax.tree.map(lambda x: x[reset_idx], env_states)
        assert env_state.pred_inst_params is not None
        # One row per named instance, in the alphabet's own predicate-keyed shape -- checked
        # through `flatten_params` so the assertion cannot encode a second layout.
        assert env.alphabet.flatten_params(pred_inst_params).shape == (
            env.alphabet.flat_param_size,
        )
