"""``label_from_margin(compute_robustness) == compute_propositions``, on every environment.

The shaping stack reads the margin and the automaton reads the label, so the two disagreeing is a
policy rewarded for approaching something that never fires. The margin is the primitive here: a
break is evidence against the margin's construction, never something to paper over on the label
side.

Both signs are covered on purpose. A random walk almost never lands on a target in a continuous
world, so the positive side comes from `_ON_TARGET`, which places the agent on a satisfying
configuration -- that is where ``H(0) = 1`` and the warehouse carry moat are decided.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import pytest

from platoltl.environments.environment import Environment
from platoltl.environments.robustness import label_from_margin
from platoltl.utils.rotation import rpy_to_quat
from test.conftest import declare_new_env_class_traced, make_shipped_env

ENV_NAMES = (
    "PosesEnv",
    "RGBZoneEnv",
    "RGBXYWarehouseEnv",
    "FalloutWorld",
)


@pytest.fixture(scope="module", params=ENV_NAMES)
def env_and_params(request):
    # This module resets every environment in turn, so each one is a legitimately new env class
    # rather than the recompile the process-wide `assert_max_traces` budget exists to catch.
    declare_new_env_class_traced(Environment.reset)
    declare_new_env_class_traced(Environment.sample_reset)
    declare_new_env_class_traced(Environment.step)
    return make_shipped_env(request.param)


def _truth_vector(env, state, params) -> jax.Array:
    """`compute_propositions`' sorted index vector as a boolean mask over propositions."""
    indices = env.compute_propositions(state, params)
    return jnp.any(
        indices[:, None] == jnp.arange(env.alphabet.num_propositions)[None, :], axis=0
    )


@eqx.filter_jit
def _rollout_states(env, params, key, num_envs=32, num_steps=40):
    """States visited by uniform-random actions, batched over episodes and stacked over steps."""
    reset_keys = jax.random.split(key, num_envs)
    states = jax.vmap(env.reset, in_axes=(0, None, None))(reset_keys, None, params)[0]

    def step(carry, step_key):
        states = carry
        keys = jax.random.split(step_key, num_envs)
        actions = jax.vmap(env.action_space(params).sample)(keys)
        next_states = jax.vmap(env.step, in_axes=(0, 0, 0, None))(
            keys, states, actions, params
        ).state
        return next_states, next_states

    _, traj = jax.lax.scan(step, states, jax.random.split(key, num_steps))
    return traj


def _place_poses(env, state, params):
    """Body 0 onto the first `pos` instance and the first `rot` target; other bodies left alone."""
    state = eqx.tree_at(
        lambda s: s.positions,
        state,
        state.positions.at[0].set(state.pred_inst_params.pos.pos_0[0]),
    )
    return eqx.tree_at(
        lambda s: s.quats,
        state,
        state.quats.at[0].set(rpy_to_quat(state.pred_inst_params.rot.rot_0[0])),
    )


def _place_rgb_zone(env, state, params):
    """Onto the centre of the zone whose colour is nearest the first `at` instance's."""
    rgb_domain = env.alphabet.spec("at").args[0]
    dists = rgb_domain.distance(
        state.pred_inst_params.at.rgb_0[0][None, :], state.perceived_zone_rgbs
    )
    return eqx.tree_at(
        lambda s: s.position, state, state.zone_centers[jnp.argmin(dists)]
    )


def _place_warehouse(env, state, params):
    """Onto the first `xy` instance, carrying an object matching the first `has` instance."""
    rgb_domain = env.alphabet.spec("has").args[0]
    dists = rgb_domain.distance(
        state.pred_inst_params.has.rgb_0[0][None, :], state.object_rgbs
    )
    state = eqx.tree_at(lambda s: s.position, state, state.pred_inst_params.xy.pos_0[0])
    return eqx.tree_at(
        lambda s: s.carrying_obj_idxs,
        state,
        jnp.array([jnp.argmin(dists), -1], dtype=state.carrying_obj_idxs.dtype),
    )


def _place_fallout(env, state, params):
    cell = env._cells(state.pred_inst_params)[0]
    return eqx.tree_at(lambda s: s.position, state, cell.astype(state.position.dtype))


_ON_TARGET = {
    "PosesEnv": _place_poses,
    "RGBZoneEnv": _place_rgb_zone,
    "RGBXYWarehouseEnv": _place_warehouse,
    "FalloutWorld": _place_fallout,
}


def _label_and_truth(env, state, params) -> tuple[jax.Array, jax.Array]:
    """The label the margin implies, and `compute_propositions`' label, for one state."""
    margins = env.compute_robustness(state, params)
    return label_from_margin(margins), _truth_vector(env, state, params)


@eqx.filter_jit
def _rollout_label_and_truth(env, traj, params) -> tuple[jax.Array, jax.Array]:
    """`_label_and_truth` over every state of a `(num_steps, num_envs)` trajectory."""
    flat = jax.tree.map(lambda x: x.reshape(-1, *x.shape[2:]), traj)
    return jax.vmap(_label_and_truth, in_axes=(None, 0, None))(env, flat, params)


@eqx.filter_jit
def _on_target_label_and_truth(
    place, env, state, params
) -> tuple[jax.Array, jax.Array]:
    """`_label_and_truth` after `place` moves the agent onto a satisfying configuration."""
    return _label_and_truth(env, place(env, state, params), params)


def test_label_matches_margin_on_rollout(env_and_params) -> None:
    env, params = env_and_params
    traj = _rollout_states(env, params, jax.random.PRNGKey(0))
    label, truth = _rollout_label_and_truth(env, traj, params)

    assert jnp.all(label == truth)


def test_label_matches_margin_on_target(env_and_params, request) -> None:
    env, params = env_and_params
    name = request.node.callspec.params["env_and_params"]

    state, _ = env.reset(jax.random.PRNGKey(1), None, params)
    label, truth = _on_target_label_and_truth(_ON_TARGET[name], env, state, params)

    assert jnp.any(truth), "placement did not satisfy any proposition"
    assert jnp.all(label == truth)
