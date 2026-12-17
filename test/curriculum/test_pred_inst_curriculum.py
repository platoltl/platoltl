"""Tests for the RGBZoneEnv predicate-instance curriculum sampling pipeline."""

import jax

from platoltl.alg.common.samplers.boolean_graph_samplers import (
    GraphBooleanReachAvoidSampler,
    reach_avoid_buffer_sizes,
)
from platoltl.alg.common.samplers.reset_sampler import DefaultResetSampler
from platoltl.alg.common.samplers.utils.formula_cache import FormulaCache
from platoltl.environments.environment import ResetOptions
from platoltl.environments.rgb_zone_env.rgb_zone_env import EnvParams, EnvState
from test.conftest import rgb_zone_pipeline

env, env_params, pred_inst_sampler = rgb_zone_pipeline()
propositions = env.propositions
assignments = env.assignments
_max_length = 3

# The env's own curriculum vocabulary: single zones plus 2-way disjuncts on both sides.
_cache = FormulaCache(propositions, assignments, disj_pure_length=2)
_vocab = [(_cache.props, 0.5), (_cache.disj_pure, 0.5)]
_max_depth = 2
_max_nodes, _max_edges = reach_avoid_buffer_sizes(
    _vocab, _vocab, max_length=_max_length, max_depth=_max_depth
)

graph_sampler = GraphBooleanReachAvoidSampler(
    depth=(1, _max_depth),
    reach_formulas=_vocab,
    avoid_formulas=_vocab,
    avoid_prob=0.5,
    alphabet=env.alphabet,
    max_length=_max_length,
    max_nodes=_max_nodes,
    max_edges=_max_edges,
)

reset_sampler = DefaultResetSampler[EnvState, EnvParams, ResetOptions](
    num_samples=100, env=env, env_params=env_params
)


def test_graph_sampler():
    key = jax.random.key(0)
    for _ in range(50):
        key, subkey = jax.random.split(key)
        goal = graph_sampler.sample(subkey)
        assert goal.seq.reach.shape[0] == _max_length
        assert goal.seq.avoid.shape[0] == _max_length


def test_pred_inst_sampler():
    key = jax.random.key(0)

    for _ in range(50):
        key, subkey = jax.random.split(key)
        partial_env_state, pred_inst_params = pred_inst_sampler.sample(subkey)
        assert partial_env_state.pred_inst_params is not None
        # Shape-checked through the alphabet rather than against a restated layout.
        assert env.alphabet.flatten_params(pred_inst_params).shape == (
            env.alphabet.flat_param_size,
        )


def test_reset_sampler():
    key = jax.random.key(0)
    key, key_pred_inst = jax.random.split(key)
    partial_env_state, _ = pred_inst_sampler.sample(key_pred_inst)

    for _ in range(10):
        key, subkey = jax.random.split(key)
        env_states = reset_sampler.sample(subkey, partial_env_state, None)
        num_resets = jax.tree.leaves(env_states)[0].shape[0]
        assert num_resets == 100


def test_full_pipeline():
    """Test the complete sampling pipeline end-to-end.

    Parameters first, then a world composed to realise them, then the reset fan-out over that
    world -- the order the whole layer is built around. The goal is drawn alongside because the
    two must agree on the alphabet, not because either feeds the other.
    """
    key = jax.random.key(0)

    for _ in range(20):
        key, key_graph, key_pred_inst, key_reset, key_sample = jax.random.split(key, 5)

        goal = graph_sampler.sample(key_graph)
        partial_env_state, pred_inst_params = pred_inst_sampler.sample(key_pred_inst)
        env_states = reset_sampler.sample(key_reset, partial_env_state, None)

        num_resets = jax.tree.leaves(env_states)[0].shape[0]
        reset_idx = jax.random.randint(key_sample, (), 0, num_resets)
        env_state = jax.tree.map(lambda x: x[reset_idx], env_states)

        assert env_state.pred_inst_params is not None
        assert env.alphabet.flatten_params(pred_inst_params).shape == (
            env.alphabet.flat_param_size,
        )
        assert goal.seq.reach.shape[0] == _max_length
        assert goal.seq.avoid.shape[0] == _max_length
