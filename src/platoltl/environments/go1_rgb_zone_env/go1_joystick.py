"""Velocity-tracking pretraining task: the environment the low-level controller trains in.

Not a plato `Environment`. A locomotion task declares no predicates and an alphabet must declare
at least one, so subclassing would mean inventing one to satisfy a constructor. What the generic
wrappers require is `reset`, `cheap_reset` and `step`, which is what this provides, so it runs
under `TimeLimitWrapper` -> `AutoResetWrapper` -> `VectorizeWrapper` and `PPO.train` unchanged.

The actor's observation comes from `locomotion.proprioception`, the same function the deployed
environment calls, so the controller cannot be trained on one vector and run on another. Reward
terms follow MuJoCo Playground's Go1 joystick task.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import mujoco

from platoltl.environments import spaces
from platoltl.environments.assets import GO1_SCENE, asset_path
from platoltl.environments.environment import EnvObservation, EnvTransition
from platoltl.environments.go1_rgb_zone_env.locomotion import (
    PROPRIOCEPTION_DIM,
    flatten,
    proprioception,
    rotate,
)
from platoltl.environments.mjx_utils import (
    WARP_BUDGET_WORLDS,
    mjx_select_state,
    put_model_and_data_source,
)
from platoltl.utils.mjx_quiet import mjx

_FEET = ("FR", "FL", "RR", "RL")
_NUM_FEET = len(_FEET)
_NUM_JOINTS = 12

# Warp contact budgets for the Go1 scene (shared with `Go1RGBZoneEnv`, which simulates the same
# model): measured ceilings with headroom.
GO1_WARP_NACONMAX_PER_WORLD = 8
GO1_WARP_NJMAX = 128
# Actor block plus the privileged extras appended in `_compute_obs`.
PRIVILEGED_DIM = PROPRIOCEPTION_DIM + 3 + 3 + 3 + 3 + 3 + 12 + 12 + 12 + 4 + 12 + 4

_DT_TOL = 1e-9


@dataclass(frozen=True)
class EnvParams:
    """Task and reward configuration.

    `max_speed` / `max_angular_velocity` are the command envelope the controller is trained over.
    A deployment that commands outside it runs the policy off-distribution, so the environment
    above this one must not declare a wider action space than these.
    """

    max_steps_in_episode: int = 1000
    # `dt` is the controller's own period, and is the rate the weights are tied to: an env
    # deploying them must run the controller at this same period. `timestep` overrides the
    # MJCF's integration step, so the rate chain is declared in one place.
    dt: float = 0.02
    timestep: float = 0.004
    sim_substeps: int = 5
    action_scale: float = 0.5
    soft_joint_pos_limit_factor: float = 0.95
    tracking_sigma: float = 0.25
    max_foot_height: float = 0.1

    # Which MJX implementation steps the physics: "jax" (XLA, any backend) or "warp" (MuJoCo-Warp
    # CUDA kernels, GPU only). Warp contact budgets are ignored under "jax"; 0 derives each for
    # the Go1 scene. `naconmax` is the contact-slot pool shared by ALL concurrently vmapped
    # worlds, `njmax` is per world.
    mjx_impl: str = "jax"
    naconmax: int = 0
    njmax: int = 0
    # Concurrent worlds the derived `naconmax` covers. Entry points set it to the realised count
    # (seeds * envs in training, episodes * batch chunks in eval) via `make_env`.
    warp_worlds: int = WARP_BUDGET_WORLDS

    max_speed: float = 1.8
    max_angular_velocity: float = 2.0
    # Mean of the exponential wait, in seconds, before a new command is drawn.
    cmd_resample_mean_s: float = 5.0
    # Probability a redrawn component is non-zero, so standing still is sampled often enough to
    # be learned rather than met only at the edges of the command box.
    cmd_nonzero_prob: float = 0.75
    # Commands below this magnitude count as "stand still" for the gait terms.
    cmd_deadband: float = 0.01

    reward_tracking_lin_vel: float = 1.0
    reward_tracking_ang_vel: float = 0.5
    reward_lin_vel_z: float = -0.5
    reward_ang_vel_xy: float = -0.05
    reward_orientation: float = -5.0
    reward_dof_pos_limits: float = -1.0
    reward_pose: float = 0.5
    reward_termination: float = -1.0
    reward_stand_still: float = -1.0
    reward_torques: float = -0.0002
    reward_action_rate: float = -0.01
    reward_energy: float = -0.001
    reward_feet_clearance: float = -2.0
    reward_feet_height: float = -0.2
    reward_feet_slip: float = -0.1
    reward_feet_air_time: float = 0.1


def make_task(**params: Any) -> "Go1JoystickEnv":
    """Build the task from `EnvParams` keyword overrides, which is the shape a config supplies.

    A config names this rather than the class: OmegaConf cannot hold a dataclass, so `EnvParams`
    cannot be built by `_target_`.
    """
    return Go1JoystickEnv(EnvParams(**params))


class JoystickObs(NamedTuple):
    """Actor and critic observations, carried side by side.

    The critic block is a superset of the actor's: `Go1LocomotionModel` concatenates the two and
    each head slices its own, so the actor never reads a privileged column.
    """

    actor: jax.Array  # shape: (PROPRIOCEPTION_DIM,)
    privileged: jax.Array  # shape: (PRIVILEGED_DIM,)


class EnvState(eqx.Module):
    """Simulator state plus the history the reward and the observation are functions of."""

    data: mjx.Data
    command: jax.Array  # shape: (2,) commanded (v_x, omega)
    last_action: jax.Array  # shape: (12,)
    last_last_action: jax.Array  # shape: (12,)
    # Seconds each foot has been airborne, zeroed on contact.
    feet_air_time: jax.Array  # shape: (4,)
    last_contact: jax.Array  # shape: (4,) bool
    # Highest each foot has reached during its current swing, zeroed on contact.
    swing_peak: jax.Array  # shape: (4,)
    steps_until_next_cmd: jax.Array  # shape: ()
    # Accumulated over the episode and reported through `info` on every step; a consumer reads
    # them on the steps where `done`.
    episode_return: jax.Array  # shape: ()
    episode_steps: jax.Array  # shape: ()


class Go1JoystickEnv(eqx.Module):
    """Go1 tracking a `(v_x, omega)` command on flat ground.

    Terminates when the torso rolls past horizontal, which is the point the controller cannot
    recover from and the LTL environment above declares a fall.
    """

    model: mjx.Model
    default_params: EnvParams
    # Where `materialise` gets its `Data`: the jax impl writes into one zeroed prototype, the warp
    # impl builds each world inside the vmapped reset. The impl not in use leaves its field None.
    _data_prototype: mjx.Data | None
    _make_data: Callable[[], mjx.Data] | None
    _home_qpos: jax.Array
    _default_pose: jax.Array
    _soft_lowers: jax.Array
    _soft_uppers: jax.Array
    # Index arrays into `sensordata` / `site_xpos`. Ordinary leaves rather than static fields:
    # an array is not hashable, so marking one static breaks jit's cache key.
    _feet_site_ids: jax.Array
    _foot_linvel_adr: jax.Array
    _contact_adr: jax.Array

    def __init__(self, params: EnvParams | None = None):
        params = params or EnvParams()
        self.default_params = params

        mj_model = mujoco.MjModel.from_xml_path(str(asset_path(GO1_SCENE)))
        mj_model.opt.ccd_iterations = 20
        mj_model.opt.timestep = params.timestep
        expected_dt = params.timestep * params.sim_substeps
        if abs(expected_dt - params.dt) > _DT_TOL:
            raise ValueError(
                f"dt={params.dt} does not divide into sim_substeps={params.sim_substeps} "
                f"physics steps of {params.timestep}s (that is {expected_dt}s). "
                "Set dt to their product."
            )

        naconmax = params.naconmax or GO1_WARP_NACONMAX_PER_WORLD * params.warp_worlds
        njmax = params.njmax or GO1_WARP_NJMAX
        self.model, self._data_prototype, self._make_data = put_model_and_data_source(
            mj_model, params.mjx_impl, naconmax, njmax
        )
        self._home_qpos = jnp.asarray(mj_model.key_qpos[0], dtype=jnp.float32)
        self._default_pose = self._home_qpos[7:]

        # Row 0 is the free joint, which has no range.
        lowers, uppers = mj_model.jnt_range[1:].T
        self._soft_lowers = jnp.asarray(
            lowers * params.soft_joint_pos_limit_factor, dtype=jnp.float32
        )
        self._soft_uppers = jnp.asarray(
            uppers * params.soft_joint_pos_limit_factor, dtype=jnp.float32
        )

        self._feet_site_ids = jnp.asarray(
            [mj_model.site(f).id for f in _FEET], dtype=jnp.int32
        )
        self._foot_linvel_adr = jnp.asarray(
            [
                list(range(adr, adr + dim))
                for adr, dim in (
                    (
                        mj_model.sensor_adr[mj_model.sensor(f"{f}_global_linvel").id],
                        mj_model.sensor_dim[mj_model.sensor(f"{f}_global_linvel").id],
                    )
                    for f in _FEET
                )
            ],
            dtype=jnp.int32,
        )
        self._contact_adr = jnp.asarray(
            [
                mj_model.sensor_adr[mj_model.sensor(f"{f}_floor_found").id]
                for f in _FEET
            ],
            dtype=jnp.int32,
        )

    def action_space(self, params: EnvParams | None = None) -> spaces.Space:  # noqa: ARG002
        """Joint-target offsets in units of `action_scale`, one per actuated joint."""
        return spaces.Box(
            low=-jnp.ones(_NUM_JOINTS, dtype=jnp.float32),
            high=jnp.ones(_NUM_JOINTS, dtype=jnp.float32),
            shape=(_NUM_JOINTS,),
            dtype=jnp.float32,
        )

    def sample_command(self, key: jax.Array, params: EnvParams) -> jax.Array:
        """Draw a `(v_x, omega)` command, zeroing each component with `1 - cmd_nonzero_prob`."""
        key_val, key_keep = jax.random.split(key)
        bounds = jnp.array([params.max_speed, params.max_angular_velocity])
        value = jax.random.uniform(key_val, shape=(2,), minval=-bounds, maxval=bounds)
        keep = jax.random.bernoulli(key_keep, params.cmd_nonzero_prob, shape=(2,))
        return value * keep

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
        """Start from the home pose, jittered in pose and velocity so the gait is not memorised."""
        params = params or self.default_params
        key_xy, key_yaw, key_vel, key_cmd, key_wait = jax.random.split(key, 5)

        qpos = self._home_qpos
        qpos = qpos.at[0:2].add(
            jax.random.uniform(key_xy, (2,), minval=-0.5, maxval=0.5)
        )
        heading = jax.random.uniform(key_yaw, (), minval=-jnp.pi, maxval=jnp.pi)
        qpos = qpos.at[3:7].set(
            jnp.array(
                [jnp.cos(heading / 2), 0.0, 0.0, jnp.sin(heading / 2)],
                dtype=jnp.float32,
            )
        )
        proto = self._data_prototype if self._make_data is None else self._make_data()
        qvel = jnp.zeros_like(proto.qvel)
        qvel = qvel.at[0:6].set(
            jax.random.uniform(key_vel, (6,), minval=-0.5, maxval=0.5)
        )

        data = proto.replace(
            qpos=qpos,
            qvel=qvel,
            ctrl=self._default_pose,
            time=jnp.zeros_like(proto.time),
        )
        state = EnvState(
            data=data,
            command=self.sample_command(key_cmd, params),
            last_action=jnp.zeros(_NUM_JOINTS, dtype=jnp.float32),
            last_last_action=jnp.zeros(_NUM_JOINTS, dtype=jnp.float32),
            feet_air_time=jnp.zeros(_NUM_FEET, dtype=jnp.float32),
            last_contact=jnp.zeros(_NUM_FEET, dtype=bool),
            swing_peak=jnp.zeros(_NUM_FEET, dtype=jnp.float32),
            steps_until_next_cmd=self._resample_steps(key_wait, params),
            episode_return=jnp.zeros((), dtype=jnp.float32),
            episode_steps=jnp.zeros((), dtype=jnp.int32),
        )
        return state, self.compute_obs(state, params)

    def cheap_reset(self, *args: Any, **kwargs: Any):
        raise NotImplementedError(
            "Go1JoystickEnv has no cheap reset; drive it with ResetStrategy.FULL."
        )

    # Not an `Environment` subclass, so this is the duck-typed copy of the base hook
    # `AutoResetWrapper` reaches for.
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
        params = params or self.default_params

        # Enforced here rather than assumed of the policy: the joint-limit and torque penalties
        # are calibrated for offsets within one `action_scale`, and an unsquashed Gaussian
        # samples well outside that. Stored back into `last_action` so the observation and the
        # action-rate penalty see what the joints were actually given.
        action = jnp.clip(action, -1.0, 1.0)
        ctrl = self._default_pose + action * params.action_scale

        def one_physics_step(data, _):
            return mjx.step(self.model, data), None

        data, _ = jax.lax.scan(
            one_physics_step,
            state.data.replace(ctrl=ctrl),
            None,
            length=params.sim_substeps,
        )

        contact = data.sensordata[self._contact_adr] > 0
        # A foot counts as down if it touched at either end of the control step, so a single
        # missed contact frame does not restart its air time.
        contact_filt = jnp.logical_or(contact, state.last_contact)
        first_contact = jnp.logical_and(state.feet_air_time > 0.0, contact_filt)
        air_time = state.feet_air_time + params.dt
        foot_z = data.site_xpos[self._feet_site_ids][..., -1]
        swing_peak = jnp.maximum(state.swing_peak, foot_z)

        terminated = self._terminated(data)
        reward, terms = self._reward(
            data,
            action,
            state,
            params,
            terminated,
            first_contact,
            contact,
            air_time,
            swing_peak,
        )

        key_cmd, key_wait = jax.random.split(key)
        due = state.steps_until_next_cmd <= 1
        next_state = EnvState(
            data=data,
            command=jnp.where(due, self.sample_command(key_cmd, params), state.command),
            last_action=action,
            last_last_action=state.last_action,
            feet_air_time=air_time * ~contact,
            last_contact=contact,
            swing_peak=swing_peak * ~contact,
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
                # The two terms the command interface is judged on; the rest only shape the gait.
                "tracking_lin_vel": terms["tracking_lin_vel"],
                "tracking_ang_vel": terms["tracking_ang_vel"],
            },
        )
        return jax.lax.stop_gradient(transition)

    def _terminated(self, data: mjx.Data) -> jax.Array:
        """True once the torso has rolled past horizontal, read off the free joint."""
        upvector = rotate(data.qpos[3:7], jnp.array([0.0, 0.0, 1.0]))
        return upvector[2] < 0.0

    def compute_obs(
        self, state: EnvState, params: EnvParams
    ) -> EnvObservation[JoystickObs]:
        # No discrete sub-action here, so no mask: this class is not an `Environment` and has
        # no `_discrete_action_mask` to defer to.
        return EnvObservation(
            features=self._compute_obs(state, params),
            discrete_mask=None,
        )

    def _compute_obs(self, state: EnvState, params: EnvParams) -> JoystickObs:  # noqa: ARG002
        """Actor block from the free joint, critic block adding what a policy cannot measure.

        The privileged extras come off `sensordata` and `actuator_force`, which a reset leaves at
        their prototype zeros: running `mjx.forward` to fill them would land on the per-step path,
        since `AutoResetWrapper` resets branchlessly. One transition per episode carries zeros
        there, and the actor block is exact throughout.
        """
        data = state.data
        proprio = proprioception(
            data, self._default_pose, state.last_action, state.command
        )
        actor = flatten(proprio)

        quat = data.qpos[3:7]
        privileged = jnp.concatenate(
            [
                actor,
                proprio.gyro,
                data.qvel[0:3],
                proprio.gravity,
                proprio.linvel,
                rotate(quat, data.qvel[3:6]),
                proprio.joint_angles,
                proprio.joint_velocities,
                data.actuator_force,
                state.last_contact.astype(jnp.float32),
                data.sensordata[self._foot_linvel_adr].ravel(),
                state.feet_air_time,
            ]
        )
        return JoystickObs(actor=actor, privileged=privileged)

    def _reward(
        self,
        data: mjx.Data,
        action: jax.Array,
        state: EnvState,
        params: EnvParams,
        terminated: jax.Array,
        first_contact: jax.Array,
        contact: jax.Array,
        air_time: jax.Array,
        swing_peak: jax.Array,
    ) -> tuple[jax.Array, dict[str, jax.Array]]:
        """Weighted sum of the tracking, posture, regularisation and gait terms, scaled by `dt`.

        Returns the total alongside the individual terms, already weighted but not `dt`-scaled.
        Clipped below at zero so an episode can never be worth ending early to escape.
        """
        quat = data.qpos[3:7]
        proprio = proprioception(data, self._default_pose, action, state.command)
        joint_angles = data.qpos[7:]
        command = state.command
        moving = jnp.linalg.norm(command) > params.cmd_deadband

        # Lateral speed has no command, so its target is a constant zero and the term penalises
        # drift rather than ignoring it.
        lin_vel_target = jnp.array([command[0], 0.0])
        lin_vel_err = jnp.sum(jnp.square(lin_vel_target - proprio.linvel[:2]))
        ang_vel_err = jnp.square(command[1] - proprio.gyro[2])

        global_angvel = rotate(quat, data.qvel[3:6])
        upvector_xy = rotate(quat, jnp.array([0.0, 0.0, 1.0]))[:2]

        out_of_limits = -jnp.clip(joint_angles - self._soft_lowers, None, 0.0)
        out_of_limits += jnp.clip(joint_angles - self._soft_uppers, 0.0, None)

        pose_weight = jnp.array([1.0, 1.0, 0.1] * 4)

        feet_vel_xy = data.sensordata[self._foot_linvel_adr][..., :2]
        feet_speed_sq = jnp.sum(jnp.square(feet_vel_xy), axis=-1)
        foot_z = data.site_xpos[self._feet_site_ids][..., -1]

        terms = {
            "tracking_lin_vel": params.reward_tracking_lin_vel
            * jnp.exp(-lin_vel_err / params.tracking_sigma),
            "tracking_ang_vel": params.reward_tracking_ang_vel
            * jnp.exp(-ang_vel_err / params.tracking_sigma),
            "lin_vel_z": params.reward_lin_vel_z * jnp.square(data.qvel[2]),
            "ang_vel_xy": params.reward_ang_vel_xy
            * jnp.sum(jnp.square(global_angvel[:2])),
            "orientation": params.reward_orientation * jnp.sum(jnp.square(upvector_xy)),
            "dof_pos_limits": params.reward_dof_pos_limits * jnp.sum(out_of_limits),
            "pose": params.reward_pose
            * jnp.exp(-jnp.sum(jnp.square(proprio.joint_angles) * pose_weight)),
            "termination": params.reward_termination * terminated.astype(jnp.float32),
            "stand_still": params.reward_stand_still
            * jnp.sum(jnp.abs(proprio.joint_angles))
            * ~moving,
            "torques": params.reward_torques
            * (
                jnp.sqrt(jnp.sum(jnp.square(data.actuator_force)))
                + jnp.sum(jnp.abs(data.actuator_force))
            ),
            "action_rate": params.reward_action_rate
            * jnp.sum(jnp.square(action - state.last_action)),
            "energy": params.reward_energy
            * jnp.sum(jnp.abs(data.qvel[6:]) * jnp.abs(data.actuator_force)),
            "feet_slip": params.reward_feet_slip
            * jnp.sum(feet_speed_sq * contact)
            * moving,
            "feet_clearance": params.reward_feet_clearance
            * jnp.sum(
                jnp.abs(foot_z - params.max_foot_height)
                * jnp.sqrt(jnp.linalg.norm(feet_vel_xy, axis=-1))
            ),
            "feet_height": params.reward_feet_height
            * jnp.sum(
                jnp.square(swing_peak / params.max_foot_height - 1.0) * first_contact
            )
            * moving,
            "feet_air_time": params.reward_feet_air_time
            * jnp.sum((air_time - 0.1) * first_contact)
            * moving,
        }
        return jnp.clip(sum(terms.values()) * params.dt, 0.0, jnp.inf), terms
