"""Velocity-tracking pretraining task for the Ant's low-level controller.

Not a plato `Environment`, for the reason `go1_rgb_zone_env.go1_joystick` gives: it provides
`reset`, `cheap_reset` and `step`, which is what `AutoResetWrapper` -> `VectorizeWrapper` and
`PPO.train` require.

The actor's observation comes from `locomotion.proprioception` and the fall test from
`locomotion.fallen`, the same functions `XYAntMazeEnv` calls.
"""

from dataclasses import dataclass
from typing import Any, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import mujoco

from platoltl.environments import spaces
from platoltl.environments.assets import ANT, asset_path
from platoltl.environments.environment import EnvObservation, EnvTransition
from platoltl.environments.go1_rgb_zone_env.locomotion import rotate
from platoltl.environments.mjx_utils import mjx_select_state, put_model_and_data_source
from platoltl.environments.xy_ant_maze_env.locomotion import (
    NUM_ACTUATORS,
    PROPRIOCEPTION_DIM,
    fallen,
    flatten,
    proprioception,
)
from platoltl.utils.mjx_quiet import mjx

# Actor block, torso height, and the free joint's six velocities.
PRIVILEGED_DIM = PROPRIOCEPTION_DIM + 1 + 6

_DT_TOL = 1e-9


@dataclass(frozen=True)
class EnvParams:
    """Task and reward configuration.

    `max_lin_vel` / `max_ang_vel` are the command envelope the controller is trained over; the
    maze env above must not command outside it.
    """

    max_steps_in_episode: int = 1000
    # `dt` is the controller period the weights are tied to; it must equal
    # `timestep * sim_substeps`.
    dt: float = 0.02
    timestep: float = 0.01
    sim_substeps: int = 2
    tracking_sigma: float = 0.25

    # Planar commands are drawn uniform in the disk of radius `max_lin_vel`.
    max_lin_vel: float = 2.2
    max_ang_vel: float = 2.0
    # Mean of the exponential wait, in seconds, before a new command is drawn.
    cmd_resample_mean_s: float = 2.0
    # Probability the planar block and, independently, the yaw rate are kept non-zero.
    cmd_nonzero_prob: float = 0.75
    # Commands below this norm count as "stand still".
    cmd_deadband: float = 0.01

    # Reset jitter half-widths.
    reset_xy_jitter: float = 0.5
    reset_base_vel_jitter: float = 0.5
    reset_joint_jitter: float = 0.1

    reward_tracking_lin_vel: float = 1.0
    reward_tracking_ang_vel: float = 0.5
    reward_lin_vel_z: float = -0.5
    reward_ang_vel_xy: float = -0.05
    reward_orientation: float = -1.0
    reward_termination: float = -1.0
    reward_action: float = -0.02
    reward_action_rate: float = -0.01
    reward_stand_still: float = -0.5


def make_task(**params: Any) -> "AntJoystickEnv":
    """Build the task from `EnvParams` keyword overrides, the shape a config supplies."""
    return AntJoystickEnv(EnvParams(**params))


class JoystickObs(NamedTuple):
    """Actor and critic observations. The critic block starts with the actor block."""

    actor: jax.Array  # shape: (PROPRIOCEPTION_DIM,)
    privileged: jax.Array  # shape: (PRIVILEGED_DIM,)


class EnvState(eqx.Module):
    data: mjx.Data
    command: jax.Array  # shape: (3,) commanded (v_x, v_y, omega), torso frame
    last_action: jax.Array  # shape: (8,)
    steps_until_next_cmd: jax.Array  # shape: ()
    # Accumulated over the episode and reported through `info` on every step.
    episode_return: jax.Array  # shape: ()
    episode_steps: jax.Array  # shape: ()


class AntJoystickEnv(eqx.Module):
    """Ant tracking a body-frame `(v_x, v_y, omega)` command with direct joint torques.

    Terminates on `locomotion.fallen`.
    """

    model: mjx.Model
    default_params: EnvParams
    _data_prototype: mjx.Data
    _home_qpos: jax.Array
    _default_pose: jax.Array

    def __init__(self, params: EnvParams | None = None):
        params = params or EnvParams()
        self.default_params = params

        mj_model = mujoco.MjModel.from_xml_path(str(asset_path(ANT)))
        mj_model.opt.timestep = params.timestep
        expected_dt = params.timestep * params.sim_substeps
        if abs(expected_dt - params.dt) > _DT_TOL:
            raise ValueError(
                f"dt={params.dt} does not equal sim_substeps={params.sim_substeps} physics "
                f"steps of {params.timestep}s ({expected_dt}s). Set dt to their product."
            )
        self.model, self._data_prototype, _ = put_model_and_data_source(
            mj_model, "jax", 0, 0
        )
        self._home_qpos = jnp.asarray(mj_model.key_qpos[0], dtype=jnp.float32)
        self._default_pose = self._home_qpos[7:]

    @property
    def default_pose(self) -> jax.Array:
        """Joint angles of the `home` keyframe, in qpos order."""
        return self._default_pose

    def action_space(self, params: EnvParams | None = None) -> spaces.Space:  # noqa: ARG002
        """Actuator controls in the MJCF's actuator order; applied clipped to [-1, 1]."""
        return spaces.Box(
            low=-jnp.ones(NUM_ACTUATORS, dtype=jnp.float32),
            high=jnp.ones(NUM_ACTUATORS, dtype=jnp.float32),
            shape=(NUM_ACTUATORS,),
            dtype=jnp.float32,
        )

    def sample_command(self, key: jax.Array, params: EnvParams) -> jax.Array:
        """Draw `(v_x, v_y, omega)`: planar part uniform in the disk, yaw rate uniform.

        The planar block and the yaw rate are each zeroed with probability
        `1 - cmd_nonzero_prob`, independently.
        """
        key_r, key_theta, key_w, key_keep = jax.random.split(key, 4)
        radius = params.max_lin_vel * jnp.sqrt(jax.random.uniform(key_r))
        theta = jax.random.uniform(key_theta, minval=-jnp.pi, maxval=jnp.pi)
        omega = jax.random.uniform(
            key_w, minval=-params.max_ang_vel, maxval=params.max_ang_vel
        )
        keep = jax.random.bernoulli(key_keep, params.cmd_nonzero_prob, shape=(2,))
        return jnp.array(
            [
                radius * jnp.cos(theta) * keep[0],
                radius * jnp.sin(theta) * keep[0],
                omega * keep[1],
            ]
        )

    def _resample_steps(self, key: jax.Array, params: EnvParams) -> jax.Array:
        wait_s = jax.random.exponential(key) * params.cmd_resample_mean_s
        return jnp.round(wait_s / params.dt).astype(jnp.int32)

    @eqx.filter_jit
    def reset(
        self,
        key: jax.Array,
        state: EnvState | None = None,  # noqa: ARG002
        params: EnvParams | None = None,
        options: Any | None = None,  # noqa: ARG002
    ) -> tuple[EnvState, EnvObservation[JoystickObs]]:
        """Start from the home pose at a uniform heading, jittered in position, joints and
        base velocity."""
        params = params or self.default_params
        key_xy, key_yaw, key_joint, key_vel, key_cmd, key_wait = jax.random.split(
            key, 6
        )

        qpos = self._home_qpos
        qpos = qpos.at[0:2].add(
            jax.random.uniform(
                key_xy,
                (2,),
                minval=-params.reset_xy_jitter,
                maxval=params.reset_xy_jitter,
            )
        )
        heading = jax.random.uniform(key_yaw, (), minval=-jnp.pi, maxval=jnp.pi)
        qpos = qpos.at[3:7].set(
            jnp.array(
                [jnp.cos(heading / 2), 0.0, 0.0, jnp.sin(heading / 2)],
                dtype=jnp.float32,
            )
        )
        qpos = qpos.at[7:].add(
            jax.random.uniform(
                key_joint,
                (NUM_ACTUATORS,),
                minval=-params.reset_joint_jitter,
                maxval=params.reset_joint_jitter,
            )
        )
        proto = self._data_prototype
        qvel = jnp.zeros_like(proto.qvel)
        qvel = qvel.at[0:6].set(
            jax.random.uniform(
                key_vel,
                (6,),
                minval=-params.reset_base_vel_jitter,
                maxval=params.reset_base_vel_jitter,
            )
        )
        data = proto.replace(
            qpos=qpos,
            qvel=qvel,
            ctrl=jnp.zeros_like(proto.ctrl),
            time=jnp.zeros_like(proto.time),
        )
        state = EnvState(
            data=data,
            command=self.sample_command(key_cmd, params),
            last_action=jnp.zeros(NUM_ACTUATORS, dtype=jnp.float32),
            steps_until_next_cmd=self._resample_steps(key_wait, params),
            episode_return=jnp.zeros((), dtype=jnp.float32),
            episode_steps=jnp.zeros((), dtype=jnp.int32),
        )
        return state, self.compute_obs(state, params)

    def cheap_reset(self, *args: Any, **kwargs: Any):
        raise NotImplementedError(
            "AntJoystickEnv has no cheap reset; drive it with ResetStrategy.FULL or FULL_NO_STATE."
        )

    # Duck-typed copy of the `Environment` hook `AutoResetWrapper` calls.
    def select_state[T](self, pred: jax.Array, on_true: T, on_false: T) -> T:
        return mjx_select_state(pred, on_true, on_false)

    @eqx.filter_jit
    def step(
        self,
        key: jax.Array,
        state: EnvState,
        action: jax.Array,
        params: EnvParams | None = None,
    ) -> EnvTransition[EnvState, JoystickObs]:
        """Apply `clip(action, -1, 1)` as torques for `sim_substeps` physics steps.

        The clipped action is what `last_action` records.
        """
        params = params or self.default_params
        action = jnp.clip(action, -1.0, 1.0)

        def one_physics_step(data, _):
            return mjx.step(self.model, data), None

        data, _ = jax.lax.scan(
            one_physics_step,
            state.data.replace(ctrl=action),
            None,
            length=params.sim_substeps,
        )

        terminated = fallen(data.qpos)
        reward, terms = self._reward(data, action, state, params, terminated)

        key_cmd, key_wait = jax.random.split(key)
        due = state.steps_until_next_cmd <= 1
        next_state = EnvState(
            data=data,
            command=jnp.where(due, self.sample_command(key_cmd, params), state.command),
            last_action=action,
            steps_until_next_cmd=jnp.where(
                due,
                self._resample_steps(key_wait, params),
                state.steps_until_next_cmd - 1,
            ),
            episode_return=state.episode_return + reward,
            episode_steps=state.episode_steps + 1,
        )

        obs = self.compute_obs(next_state, params)
        transition = EnvTransition(
            state=next_state,
            observation=obs,
            reward=reward,
            terminated=terminated,
            truncated=jnp.array(False, dtype=jnp.bool),
            terminal_observation=obs,
            propositions=jnp.zeros((0,), dtype=jnp.int32),
            info={
                "episode_return": next_state.episode_return,
                "episode_length": next_state.episode_steps,
                "terminated": terminated,
                "tracking_lin_vel": terms["tracking_lin_vel"],
                "tracking_ang_vel": terms["tracking_ang_vel"],
            },
        )
        return jax.lax.stop_gradient(transition)

    def compute_obs(
        self, state: EnvState, params: EnvParams
    ) -> EnvObservation[JoystickObs]:
        return EnvObservation(
            features=self._compute_obs(state, params),
            discrete_mask=None,
        )

    def _compute_obs(self, state: EnvState, params: EnvParams) -> JoystickObs:  # noqa: ARG002
        data = state.data
        actor = flatten(
            proprioception(data, self._default_pose, state.last_action, state.command)
        )
        privileged = jnp.concatenate([actor, data.qpos[2:3], data.qvel[0:6]])
        return JoystickObs(actor=actor, privileged=privileged)

    def _reward(
        self,
        data: mjx.Data,
        action: jax.Array,
        state: EnvState,
        params: EnvParams,
        terminated: jax.Array,
    ) -> tuple[jax.Array, dict[str, jax.Array]]:
        """Weighted sum of tracking, posture and regularisation terms, scaled by `dt`.

        Returns the total alongside the weighted, unscaled terms. Clipped below at zero so ending
        an episode early is never worth more than continuing it.
        """
        quat = data.qpos[3:7]
        proprio = proprioception(data, self._default_pose, action, state.command)
        command = state.command
        moving = jnp.linalg.norm(command) > params.cmd_deadband

        lin_vel_err = jnp.sum(jnp.square(command[:2] - proprio.linvel[:2]))
        ang_vel_err = jnp.square(command[2] - proprio.gyro[2])
        world_angvel = rotate(quat, data.qvel[3:6])
        upvector_xy = rotate(quat, jnp.array([0.0, 0.0, 1.0]))[:2]

        terms = {
            "tracking_lin_vel": params.reward_tracking_lin_vel
            * jnp.exp(-lin_vel_err / params.tracking_sigma),
            "tracking_ang_vel": params.reward_tracking_ang_vel
            * jnp.exp(-ang_vel_err / params.tracking_sigma),
            "lin_vel_z": params.reward_lin_vel_z * jnp.square(data.qvel[2]),
            "ang_vel_xy": params.reward_ang_vel_xy
            * jnp.sum(jnp.square(world_angvel[:2])),
            "orientation": params.reward_orientation * jnp.sum(jnp.square(upvector_xy)),
            "termination": params.reward_termination * terminated.astype(jnp.float32),
            "action": params.reward_action * jnp.sum(jnp.square(action)),
            "action_rate": params.reward_action_rate
            * jnp.sum(jnp.square(action - state.last_action)),
            "stand_still": params.reward_stand_still
            * jnp.sum(jnp.abs(proprio.joint_angles))
            * ~moving,
        }
        return jnp.clip(sum(terms.values()) * params.dt, 0.0, jnp.inf), terms
