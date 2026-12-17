"""`AntJoystickEnv` contract and the controller artifact round trip."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from platoltl.environments.xy_ant_maze_env.ant_joystick import (
    PRIVILEGED_DIM,
    make_task,
)
from platoltl.environments.xy_ant_maze_env.ant_locomotion_model import (
    AntLocomotionModel,
    save_controller,
)
from platoltl.environments.xy_ant_maze_env.locomotion import (
    NUM_ACTUATORS,
    PROPRIOCEPTION_DIM,
    ZeroTorqueController,
    fallen,
    load_controller,
    proprioception,
)

_NUM_ENVS = 4
# The MJCF's `home` keyframe.
_HOME_QPOS = jnp.array(
    [0.0, 0.0, 0.55, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -1.0, 0.0, -1.0, 0.0, 1.0]
)


@pytest.fixture(scope="module")
def env():
    return make_task()


@pytest.mark.slow
def test_reset_and_step_shapes_under_jit_vmap(env):
    keys = jax.random.split(jax.random.key(0), _NUM_ENVS)
    state, obs = jax.jit(jax.vmap(env.reset))(keys)
    assert obs.features.actor.shape == (_NUM_ENVS, PROPRIOCEPTION_DIM)
    assert obs.features.privileged.shape == (_NUM_ENVS, PRIVILEGED_DIM)
    assert obs.discrete_mask is None

    actions = jax.random.uniform(
        jax.random.key(1), (_NUM_ENVS, NUM_ACTUATORS), minval=-2.0, maxval=2.0
    )
    t = jax.jit(jax.vmap(env.step))(keys, state, actions)
    assert t.observation.features.actor.shape == (_NUM_ENVS, PROPRIOCEPTION_DIM)
    assert t.reward.shape == (_NUM_ENVS,)
    assert t.terminated.shape == (_NUM_ENVS,)
    rewards = np.asarray(t.reward)
    assert np.all(np.isfinite(rewards)) and np.all(rewards >= 0.0)
    # Out-of-range actions are clipped before they are recorded.
    np.testing.assert_allclose(t.state.last_action, jnp.clip(actions, -1.0, 1.0))
    for name in (
        "episode_return",
        "episode_length",
        "terminated",
        "tracking_lin_vel",
        "tracking_ang_vel",
    ):
        assert t.info[name].shape == (_NUM_ENVS,)


def test_sampled_commands_stay_in_the_envelope(env):
    params = env.default_params
    cmds = jax.vmap(lambda k: env.sample_command(k, params))(
        jax.random.split(jax.random.key(0), 2048)
    )
    planar = np.linalg.norm(np.asarray(cmds[:, :2]), axis=-1)
    assert planar.max() <= params.max_lin_vel + 1e-6
    assert np.abs(np.asarray(cmds[:, 2])).max() <= params.max_ang_vel + 1e-6
    assert (planar == 0.0).any() and (np.asarray(cmds[:, 2]) == 0.0).any()


def test_fallen_fires_upside_down():
    qpos = _HOME_QPOS
    assert not bool(fallen(qpos))
    # A half-turn about x leaves the torso at its home height but inverted.
    upside_down = qpos.at[3:7].set(jnp.array([0.0, 1.0, 0.0, 0.0]))
    assert bool(fallen(upside_down))
    assert bool(fallen(qpos.at[2].set(0.1)))


@pytest.mark.slow
def test_zero_torque_stands_for_twenty_seconds(env):
    """With no torque the Ant settles onto its joint limits without falling."""
    state, _ = env.reset(jax.random.key(0))
    steps = int(round(20.0 / env.default_params.dt))
    controller = ZeroTorqueController()

    def body(state, key):
        obs = proprioception(
            state.data, env.default_pose, state.last_action, state.command
        )
        t = env.step(key, state, controller(obs))
        return t.state, t.terminated

    _, terminated = jax.jit(
        lambda s: jax.lax.scan(body, s, jax.random.split(jax.random.key(1), steps))
    )(state)
    assert not bool(terminated.any())


@pytest.mark.slow
def test_controller_round_trip(env, tmp_path):
    params = env.default_params
    model = AntLocomotionModel(jax.random.key(0))
    path = tmp_path / "ant.eqx"
    save_controller(path, model, params)

    loaded = load_controller(path, params.max_lin_vel, params.max_ang_vel, params.dt)
    obs = jax.random.normal(jax.random.key(1), (PROPRIOCEPTION_DIM,))
    batched = obs[None, :]
    no_eps = jnp.zeros((1,), dtype=bool)
    np.testing.assert_array_equal(
        loaded.actor(batched, no_eps).mode(), model.actor(batched, no_eps).mode()
    )

    with pytest.raises(ValueError, match="max_lin_vel"):
        load_controller(path, params.max_lin_vel + 0.1, params.max_ang_vel, params.dt)
    with pytest.raises(ValueError, match="max_lin_vel"):
        load_controller(path, params.max_lin_vel, params.max_ang_vel + 0.1, params.dt)
    with pytest.raises(ValueError, match="control period"):
        load_controller(path, params.max_lin_vel, params.max_ang_vel, params.dt * 2)


@pytest.mark.slow
def test_actor_reads_only_the_proprioception_block():
    """The actor head consumes the first PROPRIOCEPTION_DIM columns and nothing privileged."""
    model = AntLocomotionModel(jax.random.key(0))
    actor_block = jax.random.normal(jax.random.key(1), (1, PROPRIOCEPTION_DIM))
    no_eps = jnp.zeros((1,), dtype=bool)
    features = [
        jnp.concatenate([actor_block, jax.random.normal(k, (1, PRIVILEGED_DIM))], -1)
        for k in jax.random.split(jax.random.key(2), 2)
    ]
    modes = [model._get_action(f, no_eps, None).mode() for f in features]
    np.testing.assert_array_equal(modes[0], modes[1])
    np.testing.assert_array_equal(modes[0], model.actor(actor_block, no_eps).mode())
    assert modes[0].shape == (1, NUM_ACTUATORS)


def test_dt_must_compose_from_substeps():
    with pytest.raises(ValueError, match="sim_substeps"):
        make_task(dt=0.05)
