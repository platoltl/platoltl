"""The Ant maze's learned `xy` robustness: expert, features, artifact checks, labels, collection."""

import dataclasses

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import platoltl
from platoltl.environments.environment import Environment
from platoltl.environments.learned_robustness import (
    build_time_to_go_net,
    load_time_to_go,
    save_time_to_go,
)
from platoltl.environments.robustness import label_from_margin
from platoltl.environments.xy_ant_maze_env import maze
from platoltl.environments.xy_ant_maze_env.expert import xy_expert_action
from platoltl.environments.xy_ant_maze_env.locomotion import heading_rotation
from platoltl.environments.xy_ant_maze_env.xy_metric import (
    XY_FEATURE_LAYOUT,
    collect_xy_data,
    xy_deployment,
    xy_feature_dim,
    xy_features,
)
from test.conftest import declare_new_env_class_traced

_CONTROLLER = "XYAntMazeEnv/controllers/ant.eqx"


def _make(**overrides):
    """The env over six goals. Each parameter set is a legitimately new env class."""
    for method in (Environment.reset, Environment.sample_reset, Environment.step):
        declare_new_env_class_traced(method)
    return platoltl.make("XYAntMazeEnv", {"xy": 6}, **overrides)


@pytest.fixture(scope="module")
def world():
    return _make()


@pytest.fixture(scope="module")
def body():
    return _make(command_frame="body")


@pytest.fixture(scope="module")
def states(world):
    env, params = world
    return jax.vmap(lambda k: env.reset(k, None, params)[0])(
        jax.random.split(jax.random.key(0), 32)
    )


def _one(states, i):
    return jax.tree.map(lambda x: x[i], states)


def _save(path, params, domain, key=0):
    dim = xy_feature_dim(params.num_rays)
    net = build_time_to_go_net(jax.random.key(key), dim, 16, 1, t_norm=20.0)
    meta = {
        "in_size": dim,
        "width": 16,
        "depth": 1,
        "feature_layout": XY_FEATURE_LAYOUT,
        "deployment": xy_deployment(params, domain),
    }
    save_time_to_go(path, net, meta)
    return net


def test_expert_body_action_is_the_world_action_in_the_heading_frame(
    world, body, states
):
    _, wp = world
    _, bp = body
    for i in range(8):
        state = _one(states, i)
        goal = state.pred_inst_params.xy.xy_0[0]
        a_w = xy_expert_action(state, goal, wp, 2.0, 1.5)
        a_b = xy_expert_action(state, goal, bp, 2.0, 1.5)
        assert a_w.shape == (2,) and a_b.shape == (3,)
        assert float(a_b[2]) == 0.0
        np.testing.assert_allclose(
            a_b[:2], heading_rotation(state.angle) @ a_w, atol=1e-6
        )
        assert float(jnp.linalg.norm(a_w)) <= 1.0 + 1e-6
        to_waypoint = maze.next_waypoint(state.position, goal) - state.position
        assert float(a_w @ to_waypoint) > 0.0


def test_expert_stops_on_the_goal(world, states):
    _, params = world
    state = _one(states, 0)
    goal = state.pred_inst_params.xy.xy_0[0]
    on_goal = eqx.tree_at(
        lambda s: s.data.qpos, state, state.data.qpos.at[0:2].set(goal)
    )
    np.testing.assert_allclose(
        xy_expert_action(on_goal, goal, params, 2.0, 1.5), 0.0, atol=1e-6
    )


@pytest.mark.parametrize("frame", ["world", "body"])
def test_features_are_the_partial_observation_then_the_goal(frame, world, body, states):
    env, params = world if frame == "world" else body
    state = _one(states, 3)
    state = eqx.tree_at(
        lambda s: s.data.qvel,
        state,
        state.data.qvel.at[0:2].set(jnp.array([1.0, -0.5])),
    )
    obs = env._compute_obs(state, params)
    feats = xy_features(env, state, params)
    assert feats.shape == (6, xy_feature_dim(params.num_rays))
    head = jnp.concatenate(
        [obs.position, obs.heading, obs.velocity, obs.yaw_rate, obs.rays]
    )
    np.testing.assert_allclose(feats[:, :-2], jnp.broadcast_to(head, (6, head.size)))
    np.testing.assert_allclose(
        feats[:, -2:],
        env.alphabet.spec("xy").args[0].normalize(state.pred_inst_params.xy.xy_0),
        atol=1e-6,
    )


def test_artifact_refuses_the_other_command_frame(world, body, tmp_path):
    env, params = world
    _, bp = body
    domain = env.alphabet.spec("xy").args[0]
    path = tmp_path / "xy.eqx"
    net = _save(path, params, domain)

    loaded = load_time_to_go(path, XY_FEATURE_LAYOUT, xy_deployment(params, domain))
    x = jnp.ones(xy_feature_dim(params.num_rays))
    assert float(loaded(x)) == pytest.approx(float(net(x)))
    with pytest.raises(ValueError, match="body_frame"):
        load_time_to_go(path, XY_FEATURE_LAYOUT, xy_deployment(bp, domain))
    with pytest.raises(ValueError, match="controller_digest"):
        load_time_to_go(
            path,
            XY_FEATURE_LAYOUT,
            xy_deployment(
                dataclasses.replace(params, controller_path=_CONTROLLER), domain
            ),
        )
    assert _make(xy_metric_path=str(path))[0].xy_metric is not None
    with pytest.raises(ValueError, match="body_frame"):
        _make(command_frame="body", xy_metric_path=str(path))


def test_learned_margin_label_matches_propositions(world, states):
    base, params = world
    net = build_time_to_go_net(
        jax.random.key(1), xy_feature_dim(params.num_rays), 32, 2, t_norm=20.0
    )
    env = type(base)(params, base.alphabet, xy_metric=net)
    n = states.data.qpos.shape[0]
    goals = states.pred_inst_params.xy.xy_0
    offsets = jax.random.uniform(jax.random.key(7), (n,), maxval=2 * params.goal_radius)
    angle = jax.random.uniform(jax.random.key(8), (n,), maxval=2 * jnp.pi)
    placed = goals[:, 0] + offsets[:, None] * jnp.stack(
        [jnp.cos(angle), jnp.sin(angle)], -1
    )
    placed_states = eqx.tree_at(
        lambda s: s.data.qpos, states, states.data.qpos.at[:, 0:2].set(placed)
    )

    def truth(state):
        indices = env.compute_propositions(state, params)
        return jnp.any(
            indices[:, None] == jnp.arange(env.alphabet.num_propositions)[None, :],
            axis=0,
        )

    held = jax.vmap(truth)(placed_states)
    g = jax.vmap(lambda s: env.compute_robustness(s, params))(placed_states)
    np.testing.assert_array_equal(label_from_margin(g), held)
    assert bool(jnp.all(jnp.where(held, g == 0.0, g <= -params.dt)))
    np.testing.assert_array_equal(held[:, 0], offsets <= params.goal_radius)


@pytest.mark.slow
def test_collection_labels_seconds_to_entry_along_each_rollout():
    env, params = _make(controller_path=_CONTROLLER)
    data, stats = collect_xy_data(
        env,
        params,
        jax.random.key(0),
        num_rollouts=8,
        chunk=8,
        horizon=40,
        prefix_max=5,
        no_prefix_frac=0.5,
        ou_theta=1.0,
        ou_sigma=1.2,
        cruise_frac=0.3,
        near_frac=1.0,
        near_band=1.0,
        brake_accel=2.0,
        stop_gain=1.5,
    )
    assert set(data) == {"features", "time_to_go", "roll_id", "step"}
    for k in ("ok", "expert_failed", "prefix_terminated", "started_inside", "samples"):
        assert k in stats
    assert stats["ok"] > 0
    assert stats["samples"] == len(data["time_to_go"])
    assert data["features"].shape == (stats["samples"], xy_feature_dim(params.num_rays))
    assert np.all(data["time_to_go"] > 0)
    for r in np.unique(data["roll_id"]):
        sel = data["roll_id"] == r
        np.testing.assert_array_equal(np.diff(data["step"][sel]), 1)
        np.testing.assert_allclose(
            np.diff(data["time_to_go"][sel]), -params.dt, atol=1e-5
        )
        assert data["time_to_go"][sel][-1] == pytest.approx(params.dt)
