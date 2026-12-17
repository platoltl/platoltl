"""The X2's learned `pos` robustness: label agreement, feature derivation, and artifact checks."""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from platoltl.environments.environment import Environment
from platoltl.environments.learned_robustness import (
    build_time_to_go_net,
    load_time_to_go,
    save_time_to_go,
)
from platoltl.environments.predicates import Alphabet
from platoltl.environments.robustness import label_from_margin
from platoltl.environments.x2_drones_env.pos_metric import (
    BODY_FEATURE_DIM,
    POS_FEATURE_DIM,
    POS_FEATURE_LAYOUT,
    pos_deployment,
    pos_features,
)
from platoltl.environments.x2_drones_env.x2_drones_env import X2DronesEnv
from test.conftest import declare_new_env_class_traced


@pytest.fixture(scope="module")
def env_and_params():
    for method in (Environment.reset, Environment.sample_reset, Environment.step):
        declare_new_env_class_traced(method)
    params = dataclasses.replace(X2DronesEnv.default_params, num_bodies=2)
    alphabet = Alphabet(X2DronesEnv.predicate_specs(params), {"pos": 3, "rot": 0})
    net = build_time_to_go_net(jax.random.key(1), POS_FEATURE_DIM, 32, 2, t_norm=5.0)
    return X2DronesEnv(params, alphabet, pos_metric=net), params


def _truth_vector(env, state, params) -> jax.Array:
    indices = env.compute_propositions(state, params)
    return jnp.any(
        indices[:, None] == jnp.arange(env.alphabet.num_propositions)[None, :], axis=0
    )


def test_learned_margin_label_matches_propositions(env_and_params):
    """`H(g)` equals the label on and off target, and is strictly negative off it."""
    env, params = env_and_params
    states = jax.vmap(env.reset, in_axes=(0, None, None))(
        jax.random.split(jax.random.key(0), 16), None, params
    )[0]
    # Drone 1's free joint is qpos[7:14]; its first three entries are the position.
    qpos = states.data.qpos.at[:, 7:10].set(states.pred_inst_params.pos.pos_0[:, 0])
    on_target = dataclasses.replace(states, data=states.data.replace(qpos=qpos))
    for batch in (states, on_target):
        g = jax.vmap(env.compute_robustness, in_axes=(0, None))(batch, params)
        truth = jax.vmap(_truth_vector, in_axes=(None, 0, None))(env, batch, params)
        np.testing.assert_array_equal(label_from_margin(g), truth)
        assert bool(jnp.all(jnp.where(truth, g == 0.0, g <= -params.dt)))
    assert bool(
        jnp.all(_truth_vector(env, jax.tree.map(lambda x: x[0], on_target), params)[0])
    )


def test_body_features_mirror_the_observation(env_and_params):
    """The per-drone features are the partial observation's position, orientation and velocity."""
    env, params = env_and_params
    state, _ = env.reset(jax.random.key(3), None, params)
    state = dataclasses.replace(
        state,
        data=state.data.replace(
            qvel=state.data.qvel.at[0:3].set(jnp.array([1.0, -2.0, 0.5]))
        ),
    )
    obs = env._compute_obs(state, params)
    pos_domain = env.alphabet.spec("pos").args[0]
    feats = pos_features(state, pos_domain, params.max_lin_vel)
    expected = jnp.concatenate(
        [obs.positions, obs.orientations, obs.velocities], axis=-1
    )
    np.testing.assert_allclose(feats[:, 0, :BODY_FEATURE_DIM], expected, atol=1e-6)
    np.testing.assert_allclose(
        feats[0, :, BODY_FEATURE_DIM:],
        pos_domain.normalize(state.pred_inst_params.pos.pos_0),
        atol=1e-6,
    )


def test_artifact_refuses_a_different_deployment(env_and_params, tmp_path):
    env, params = env_and_params
    pos_domain = env.alphabet.spec("pos").args[0]
    net = build_time_to_go_net(jax.random.key(2), POS_FEATURE_DIM, 16, 1, t_norm=5.0)
    deployment = pos_deployment(params, pos_domain)
    path = tmp_path / "pos.eqx"
    meta = {
        "in_size": POS_FEATURE_DIM,
        "width": 16,
        "depth": 1,
        "feature_layout": POS_FEATURE_LAYOUT,
        "deployment": deployment,
    }
    save_time_to_go(path, net, meta)

    loaded = load_time_to_go(path, POS_FEATURE_LAYOUT, deployment)
    x = jnp.ones(POS_FEATURE_DIM)
    assert float(loaded(x)) == pytest.approx(float(net(x)))
    with pytest.raises(ValueError, match="max_lin_vel"):
        load_time_to_go(path, POS_FEATURE_LAYOUT, {**deployment, "max_lin_vel": 6.0})
    with pytest.raises(ValueError, match="feature layout"):
        load_time_to_go(path, "x2-pos-v0", deployment)
