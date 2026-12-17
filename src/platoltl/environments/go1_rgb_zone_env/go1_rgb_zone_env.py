"""RGBZoneEnv's task on an MJX quadruped.

The zones stay non-physical trigger regions, so `mjx.Model` is static and the alphabet,
curriculum and shaping are the ones `RGBZoneEnv` already declares. What changes is the body
underneath: a Go1 driven by a low-level controller that tracks the `(v_x, omega)` command
the LTL policy emits.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, override

import equinox as eqx
import jax
import jax.numpy as jnp
import mujoco

from platoltl.environments import spaces
from platoltl.environments.assets import GO1_SCENE, asset_path
from platoltl.environments.go1_rgb_zone_env.go1_joystick import (
    GO1_WARP_NACONMAX_PER_WORLD,
    GO1_WARP_NJMAX,
)
from platoltl.environments.go1_rgb_zone_env.locomotion import (
    LowLevelController,
    StandStillController,
    load_controller,
    proprioception,
    rotate,
    yaw,
)
from platoltl.environments.mjx_utils import (
    WARP_BUDGET_WORLDS,
    mjx_select_state,
    mjx_traj_state,
    put_model_and_data_source,
)
from platoltl.environments.rgb_zone_env.rgb_zone_env import EnvParams as ZoneEnvParams
from platoltl.environments.rgb_zone_env.rgb_zone_env import (
    LidarObsFeatures,
    ObsFeatures,
    PrivilegedObsFeatures,
    PrivilegedRGBLidarObsFeatures,
    RGBLidarObsFeatures,
    RGBZoneEnv,
)
from platoltl.utils.mjx_quiet import mjx

# Tolerance on `dt == timestep * sim_substeps`, which compares two declared constants.
_DT_TOL = 1e-9


@dataclass(frozen=True)
class EnvParams(ZoneEnvParams):
    # Integration step, overriding the MJCF's own so the rate chain is declared in one place.
    timestep: float
    # Physics steps per controller step, and controller steps per `dt`. The controller runs at
    # the rate it was pretrained at (`timestep * sim_substeps`); `control_substeps` holds one
    # velocity command across that many of its steps, so `dt` need not equal the controller's.
    sim_substeps: int
    control_substeps: int
    # Joint-target offset per unit of controller output, in radians.
    action_scale: float
    # Torso height below which the episode ends, in metres. A backstop under the attitude test
    # for a collapse that never rolls; it must stay well clear of the gait's own trough, which
    # dips ~0.09 m below the standing height.
    fall_height: float
    # Which MJX implementation steps the physics: "jax" (XLA, any backend) or "warp" (MuJoCo-Warp
    # CUDA kernels, GPU only). Task-visible behaviour is identical, but trajectories are not
    # bit-comparable across implementations.
    mjx_impl: str
    # Warp contact budgets, ignored under "jax"; 0 derives each for the Go1 scene. `naconmax` is
    # the contact-slot pool shared by ALL concurrently vmapped worlds, `njmax` is per world.
    naconmax: int
    njmax: int
    # Concurrent worlds the derived `naconmax` covers. Entry points set it to the realised count
    # (seeds * envs in training, episodes * batch chunks in eval) via `make_env`.
    warp_worlds: int
    # Controller weights written by `scripts/train/pretrain_controller.py`, relative to `DATA_DIR`.
    # Unset stands the robot still, which tracks no velocity, so a task is not learnable.
    controller_path: str | None = None


class ResetDescriptor(eqx.Module):
    """What a reset draws and the curriculum banks, one entry per world.

    Holds no `mjx.Data`: every derived field in one is recomputed by the next `mjx.step`, so
    banking them would multiply the bank by ~100x to store what is about to be overwritten.
    `qvel` is absent for the same reason it is not drawn -- the robot always starts at rest.
    """

    qpos: jax.Array  # shape: (nq,)
    zone_centers: jax.Array  # shape: (N*I, 2)
    zone_idxs: jax.Array  # shape: (N*I,) in [0, I)
    zone_rgbs: jax.Array  # shape: (N*I, 3) — TRUE (clean) zone colours
    perceived_zone_rgbs: jax.Array  # shape: (N*I, 3)
    pred_inst_params: tuple


class EnvState(eqx.Module):
    """What a step consumes: the descriptor's world, plus the simulator state it describes."""

    data: mjx.Data
    # The command the LTL policy last issued, and the offsets the controller last returned.
    # Both feed the low-level policy's view of itself, which is a function of its own history.
    command: jax.Array  # shape: (2,)
    last_action: jax.Array  # shape: (12,)
    zone_centers: jax.Array
    zone_idxs: jax.Array
    zone_rgbs: jax.Array
    perceived_zone_rgbs: jax.Array
    pred_inst_params: tuple

    # All three index the last axis, so they read the same off a single state and off a stack of
    # them, which is what `plot_trajectories` and `replay_trajectories` are handed.

    @property
    def position(self) -> jax.Array:
        """Torso position in the plane, which is what every zone predicate measures against."""
        return self.data.qpos[..., 0:2]

    @property
    def angle(self) -> jax.Array:
        return yaw(self.data.qpos[..., 3:7])

    @property
    def height(self) -> jax.Array:
        return self.data.qpos[..., 2]


class Go1RGBZoneEnv(RGBZoneEnv):
    """RGBZoneEnv's alphabet, observation space and labelling, on a simulated quadruped.

    Zone geometry, palette composition, lidar, propositions and robustness are inherited
    unchanged. The overrides are the four hooks that touch the body: the reset draw, its
    expansion, the step, and the proprioceptive half of the observation.
    """

    model: mjx.Model
    controller: LowLevelController
    # Where `materialise` gets its `Data`: the jax impl writes into one zeroed prototype, the warp
    # impl builds each world inside the vmapped reset. The impl not in use leaves its field None.
    _data_prototype: mjx.Data | None
    _make_data: Callable[[], mjx.Data] | None
    _home_qpos: jax.Array
    _default_pose: jax.Array

    default_params = EnvParams(
        max_steps_in_episode=1000,
        exteroception="rgb_lidar",
        world_size=6.6,
        spawn_margin=0.25,
        zone_radius=0.4,
        num_idxs=4,
        zones_per_idx=2,
        keepout_radius=0.55,
        num_lidar_bins=32,
        exp_gain=0.5,
        # timestep x sim_substeps x control_substeps.
        dt=0.06,
        drag=0.08,
        # The action space is a velocity command. `load_controller` refuses a box wider than the
        # envelope the controller was pretrained over; how far below that edge to sit is a
        # judgement.
        max_speed=1.5,
        max_force=2.0,
        max_angular_velocity=1.5,
        rgb_tol=0.25,
        rgb_keepout=0.7,
        rgb_noise_sigma=0.0,
        timestep=0.004,
        sim_substeps=5,
        control_substeps=3,
        action_scale=0.5,
        fall_height=0.10,
        mjx_impl="jax",
        naconmax=0,
        njmax=0,
        warp_worlds=WARP_BUDGET_WORLDS,
    )

    def __init__(self, params, alphabet, controller: LowLevelController | None = None):
        super().__init__(params, alphabet)
        mj_model = mujoco.MjModel.from_xml_path(str(asset_path(GO1_SCENE)))
        mj_model.opt.ccd_iterations = 20
        mj_model.opt.timestep = params.timestep
        control_dt = params.timestep * params.sim_substeps
        expected_dt = control_dt * params.control_substeps
        if abs(expected_dt - params.dt) > _DT_TOL:
            raise ValueError(
                f"dt={params.dt} does not divide into control_substeps="
                f"{params.control_substeps} controller steps of sim_substeps="
                f"{params.sim_substeps} physics steps of {params.timestep}s "
                f"(that is {expected_dt}s). Set dt to their product."
            )
        naconmax = params.naconmax or GO1_WARP_NACONMAX_PER_WORLD * params.warp_worlds
        njmax = params.njmax or GO1_WARP_NJMAX
        self.model, self._data_prototype, self._make_data = put_model_and_data_source(
            mj_model, params.mjx_impl, naconmax, njmax
        )
        self._home_qpos = jnp.asarray(mj_model.key_qpos[0], dtype=jnp.float32)
        self._default_pose = self._home_qpos[7:]
        # An explicit controller wins over the configured path, so a test or a probe can drive
        # the env without a trained artifact on disk.
        if controller is None and params.controller_path is not None:
            controller = load_controller(
                params.controller_path,
                params.max_speed,
                params.max_angular_velocity,
                control_dt,
            )
        self.controller = controller or StandStillController()

    @override
    def _action_space(self, params: EnvParams) -> spaces.Space:
        """Commanded forward speed and turn rate, in the same box `RGBZoneEnv` declares."""
        return spaces.Box(
            low=jnp.array(
                [-params.max_speed, -params.max_angular_velocity], dtype=jnp.float32
            ),
            high=jnp.array(
                [params.max_speed, params.max_angular_velocity], dtype=jnp.float32
            ),
            shape=(2,),
            dtype=jnp.float32,
        )

    @eqx.filter_jit
    @override
    def _sample_reset(
        self,
        key: jax.Array,
        descriptor: ResetDescriptor | None,
        params: EnvParams,
        options: Any | None = None,
    ) -> ResetDescriptor:
        key_zones, key_pos, key_angle, key_pred_insts, key_noise, key_palette = (
            jax.random.split(key, 6)
        )

        if (
            descriptor is not None
            and getattr(descriptor, "pred_inst_params", None) is not None
        ):
            pred_inst_params = descriptor.pred_inst_params
        else:
            pred_inst_params = self._sample_pred_inst_params(key_pred_insts)

        if (
            descriptor is not None
            and getattr(descriptor, "zone_rgbs", None) is not None
        ):
            zone_rgbs = descriptor.zone_rgbs
        else:
            zone_rgbs = jnp.repeat(
                self._compose_palette(key_palette, params, pred_inst_params),
                params.zones_per_idx,
                axis=0,
            )

        centers, idxs = self._sample_zones(key_zones, params)
        agent_pos = self._sample_agent_position(key_pos, params, centers)
        heading = jax.random.uniform(key_angle, shape=(), minval=-jnp.pi, maxval=jnp.pi)

        # Standing pose, moved to the drawn spot and turned to the drawn heading. Only the
        # free joint differs between worlds; the twelve leg joints are the keyframe's.
        qpos = self._home_qpos.at[0:2].set(agent_pos)
        qpos = qpos.at[3:7].set(
            jnp.array(
                [jnp.cos(heading / 2), 0.0, 0.0, jnp.sin(heading / 2)],
                dtype=jnp.float32,
            )
        )

        return ResetDescriptor(
            qpos=qpos,
            zone_centers=centers,
            zone_idxs=idxs,
            zone_rgbs=zone_rgbs,
            perceived_zone_rgbs=self._perceive_rgbs(zone_rgbs, key_noise, params),
            pred_inst_params=pred_inst_params,
        )

    @override
    def select_state[T](self, pred: jax.Array, on_true: T, on_false: T) -> T:
        return mjx_select_state(pred, on_true, on_false)

    @override
    def traj_state(self, state: Any) -> Any:
        return mjx_traj_state(state)

    @override
    def materialise(self, descriptor: ResetDescriptor, params: EnvParams) -> EnvState:
        """Write the drawn pose into the prototype `Data`.

        No pipeline stage runs here. Every field this leaves at its prototype value is
        recomputed from `qpos`/`qvel` by the `mjx.step` at the top of the next step, and
        nothing between now and then reads one: the observation is derived from the free
        joint, and the propositions from the zone fields.
        """
        proto = self._data_prototype if self._make_data is None else self._make_data()
        data = proto.replace(
            qpos=descriptor.qpos,
            qvel=jnp.zeros_like(proto.qvel),
            ctrl=self._default_pose,
            time=jnp.zeros_like(proto.time),
        )
        return EnvState(
            data=data,
            command=jnp.zeros(2, dtype=jnp.float32),
            last_action=jnp.zeros_like(self._default_pose),
            zone_centers=descriptor.zone_centers,
            zone_idxs=descriptor.zone_idxs,
            zone_rgbs=descriptor.zone_rgbs,
            perceived_zone_rgbs=descriptor.perceived_zone_rgbs,
            pred_inst_params=descriptor.pred_inst_params,
        )

    @override
    def _step(
        self,
        key: jax.Array,
        state: EnvState,
        action: jax.Array,
        params: EnvParams,
    ) -> tuple[EnvState, jax.Array, jax.Array, dict[Any, Any]]:
        command = jnp.array(
            [
                jnp.clip(
                    action[0] * params.max_speed, -params.max_speed, params.max_speed
                ),
                jnp.clip(
                    action[1] * params.max_angular_velocity,
                    -params.max_angular_velocity,
                    params.max_angular_velocity,
                ),
            ]
        )

        def one_physics_step(data, _):
            return mjx.step(self.model, data), None

        # The controller re-reads proprioception every `sim_substeps` physics steps, so it keeps
        # running at its pretrained rate whatever `control_substeps` is; only `command` is held.
        def one_control_step(carry, _):
            data, last_action = carry
            offsets = self.controller(
                proprioception(data, self._default_pose, last_action, command)
            )
            ctrl = self._default_pose + offsets * params.action_scale
            data, _ = jax.lax.scan(
                one_physics_step,
                data.replace(ctrl=ctrl),
                None,
                length=params.sim_substeps,
            )
            return (data, offsets), None

        (data, offsets), _ = jax.lax.scan(
            one_control_step,
            (state.data, state.last_action),
            None,
            length=params.control_substeps,
        )

        next_state = EnvState(
            data=data,
            command=command,
            last_action=offsets,
            zone_centers=state.zone_centers,
            zone_idxs=state.zone_idxs,
            zone_rgbs=state.zone_rgbs,
            perceived_zone_rgbs=self._perceive_rgbs(state.zone_rgbs, key, params),
            pred_inst_params=state.pred_inst_params,
        )

        half_size = params.world_size / 2.0
        left_world = jnp.any(jnp.abs(next_state.position) > half_size)
        # Rolled past horizontal is the controller's own point of no return, and is what it was
        # pretrained against; the height test only catches a collapse that stays upright.
        upright = rotate(next_state.data.qpos[3:7], jnp.array([0.0, 0.0, 1.0]))[2]
        fallen = jnp.logical_or(upright < 0.0, next_state.height < params.fall_height)
        reward = jnp.zeros((), dtype=jnp.float32)
        return next_state, reward, jnp.logical_or(left_world, fallen), {}

    @override
    def _compute_obs(self, state: EnvState, params: EnvParams) -> ObsFeatures:
        """The same features `RGBZoneEnv` reports, read off the free joint.

        Linear velocity is world-frame in a MuJoCo free joint and angular velocity is
        body-frame, so only the former is rotated. `acceleration` carries the standing
        command: `RGBZoneEnv`'s is the last applied force in the torso frame, which under a
        velocity interface is the last commanded speed.
        """
        c, s = jnp.cos(state.angle), jnp.sin(state.angle)
        rot = jnp.array([[c, s], [-s, c]])

        velocity = rot @ state.data.qvel[0:2] / params.max_speed
        angular_velocity = (state.data.qvel[5] / params.max_angular_velocity).reshape(1)
        acceleration = jnp.array([state.command[0] / params.max_speed, 0.0])

        if params.exteroception == "lidar":
            return LidarObsFeatures(
                acceleration=acceleration,
                velocity=velocity,
                angular_velocity=angular_velocity,
                lidar=self._compute_lidar(state, params),
            )
        elif params.exteroception == "rgb_lidar":
            return RGBLidarObsFeatures(
                acceleration=acceleration,
                velocity=velocity,
                angular_velocity=angular_velocity,
                rgb_lidar=self._compute_rgb_lidar(state, params),
            )
        elif params.exteroception == "privileged":
            return PrivilegedObsFeatures(
                acceleration=acceleration,
                velocity=velocity,
                angular_velocity=angular_velocity,
                privileged=self._compute_privileged(state, params),
            )
        elif params.exteroception == "privileged_rgb_lidar":
            return PrivilegedRGBLidarObsFeatures(
                acceleration=acceleration,
                velocity=velocity,
                angular_velocity=angular_velocity,
                rgb_lidar=self._compute_rgb_lidar(state, params),
                flat_norm_params=self.alphabet.flatten_params(
                    state.pred_inst_params, normalise=True
                ),
            )
        raise ValueError(f"Unknown exteroception: {params.exteroception}")

    @override
    def get_renderer(self, env_params: EnvParams, **kwargs):
        # Imported here rather than at module scope: the renderer pulls in pygame and opens a
        # window on construction, which a training run has no use for.
        from platoltl.environments.go1_rgb_zone_env.renderer import Renderer

        return Renderer(self, env_params, **kwargs)
