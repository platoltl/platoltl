"""PosesEnv's task on a swarm of simulated quadcopters.

The spheres stay non-physical trigger regions and the alphabet, curriculum and shaping are the
ones `PosesEnv` already declares. What changes is the body underneath: `num_bodies` Skydio X2
drones in one MJX world, each driven by a classical controller that tracks the velocity command
the LTL policy emits.

Two things narrow the parent. The action is 4-D per drone rather than a 6-D twist -- a quadrotor
translates *by* rolling and pitching, so `wx`/`wy` are not commandable independently of `vx`/`vy`
-- and the command frame is yaw-only, so `vx` means the same direction whether or not the drone is
tilting to accelerate.

The drones do not collide: their shipped geometry cannot in MJX, and the separation they must keep
is enforced as a termination at sphere-hull radii instead.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, NamedTuple, override

import equinox as eqx
import jax
import jax.numpy as jnp
import mujoco
from jax import lax

from platoltl.environments import spaces
from platoltl.environments.assets import X2_DRONE, asset_path
from platoltl.environments.environment import ResetOptions
from platoltl.environments.learned_robustness import (
    TimeToGoNet,
    load_time_to_go,
    time_to_go_margin,
)
from platoltl.environments.mjx_utils import (
    WARP_BUDGET_WORLDS,
    mjx_select_state,
    mjx_traj_state,
    put_model_and_data_source,
)
from platoltl.environments.poses_env.poses_env import EnvParams as PosesEnvParams
from platoltl.environments.poses_env.poses_env import EnvState as PosesEnvState
from platoltl.environments.poses_env.poses_env import PosesEnv
from platoltl.environments.predicates import Domain
from platoltl.environments.robustness import tolerance_margin
from platoltl.environments.x2_drones_env.control import (
    DroneController,
    advance_yaw_ref,
    rotate_yaw_inverse,
    yaw,
)
from platoltl.environments.x2_drones_env.pos_metric import (
    POS_FEATURE_LAYOUT,
    pos_deployment,
    pos_features,
)
from platoltl.utils.mjx_quiet import mjx
from platoltl.utils.rotation import geodesic_angle, quat_to_sixd, rpy_to_quat

# What a reset draws and the curriculum banks: the parent's state, which is already exactly a pose
# per body plus the predicate instances. No `mjx.Data` -- every field in one is recomputed by the
# next `mjx.step`, so banking them would multiply the bank to store what is about to be overwritten.
ResetDescriptor = PosesEnvState

# Widths of one free joint's slice of `qpos` and `qvel`: position + quaternion, and the twist.
_FREE_JOINT_QPOS = 7
_FREE_JOINT_QVEL = 6

# Per-drone action: [vx, vy, vz, yaw_rate].
_ACTION_DIM = 4

_SIXD_DIM = 6
_MAX_SAMPLING_ITERS = 1000

# Warp contact budgets. The drones cannot collide (module docstring) and the world has no floor,
# so these are token allocations warp's `make_data` requires, not measured ceilings.
_WARP_NACONMAX_PER_WORLD = 4
_WARP_NJMAX_PER_DRONE = 16

# Tolerance on `dt == timestep * sim_substeps`, which compares two declared constants.
_DT_TOL = 1e-9


@dataclass(frozen=True)
class EnvParams(PosesEnvParams):
    # Physics steps per control step. `dt` is the control step; the MJCF's own timestep is the
    # physics step, and the two must divide. The controller runs once per physics step, not per
    # control step: it is arithmetic, so the tighter attitude loop is free.
    sim_substeps: int
    # Half the centre separation two drones may reach before the episode ends, in metres. The
    # default is the X2's sphere-hull radius about its centre of mass, so the default breach is
    # prop-tip contact. Because a breach terminates, contact forces are never exercised and this is
    # equivalent to a physical hull rather than an approximation of one.
    separation_radius: float
    # Whether the observation carries the per-drone proximity sensors. Off leaves the observation
    # exactly as the drones alone determine it, so a model trained without them still loads.
    observe_proximity: bool
    # Sharpness of each sensor's exponential field, per metre. Large is local: the sensor stays
    # near zero until the last few metres, which is what makes it a warning rather than a second
    # reading of where the drone is. Ignored unless `observe_proximity`.
    wall_proximity_sharpness: float
    separation_proximity_sharpness: float
    # Which MJX implementation steps the physics: "jax" (XLA, any backend) or "warp" (MuJoCo-Warp
    # CUDA kernels, GPU only). Task-visible behaviour is identical, but trajectories are not
    # bit-comparable across implementations.
    mjx_impl: str
    # Warp contact budgets, ignored under "jax"; 0 derives each from the drone count. `naconmax`
    # is the contact-slot pool shared by ALL concurrently vmapped worlds, `njmax` is per world.
    naconmax: int
    njmax: int
    # Concurrent worlds the derived `naconmax` covers. Entry points set it to the realised count
    # (seeds * envs in training, episodes * batch chunks in eval) via `make_env`.
    warp_worlds: int
    # Learned `pos` robustness written by `scripts/train/pretrain_robustness.py`, relative to
    # `DATA_DIR`. Unset uses the hand distance margin.
    pos_metric_path: str | None = None


def build_model(num_drones: int) -> mujoco.MjModel:
    """Compile a world holding `num_drones` copies of the vendored X2.

    The drones are stacked at the origin; every reset overwrites their free joints, so where they
    are attached does not survive `materialise`. Simulation options are read off the drone's own
    MJCF rather than restated here, since `attach_body` carries the body only.
    """
    spec = mujoco.MjSpec()
    for i in range(num_drones):
        # `attach_body` consumes the child body, so the source is re-read for each drone.
        drone = mujoco.MjSpec.from_file(str(asset_path(X2_DRONE)))
        if i == 0:
            spec.option.timestep = drone.option.timestep
            spec.option.density = drone.option.density
            spec.option.viscosity = drone.option.viscosity
            spec.option.integrator = drone.option.integrator
        spec.worldbody.add_frame().attach_body(drone.body("x2"), f"d{i}_", "")
    return spec.compile()


def _per_body(flat: jax.Array, width: int) -> jax.Array:
    """Split a flat per-joint array into one row per drone, keeping any leading batch axes.

    Reads the same off a single state and off a stack of them, which is what `plot_trajectories`
    and `replay_trajectories` are handed.
    """
    return flat.reshape(*flat.shape[:-1], flat.shape[-1] // width, width)


class EnvState(eqx.Module):
    """What a step consumes: the simulator state, plus what the controller carries between steps."""

    data: mjx.Data
    # The attitude loop's integrated heading reference, one per drone, held within a bounded lead of
    # the drone's own heading. Without it yaw has only rate feedback and drifts.
    yaw_ref: jax.Array  # shape: (num_bodies,)
    pred_inst_params: tuple

    @property
    def positions(self) -> jax.Array:
        return _per_body(self.data.qpos, _FREE_JOINT_QPOS)[..., 0:3]

    @property
    def quats(self) -> jax.Array:
        return _per_body(self.data.qpos, _FREE_JOINT_QPOS)[..., 3:7]

    @property
    def velocities(self) -> jax.Array:
        """Linear velocity per drone, world frame -- how a MuJoCo free joint reports it."""
        return _per_body(self.data.qvel, _FREE_JOINT_QVEL)[..., 0:3]

    @property
    def angular_velocities(self) -> jax.Array:
        """Angular velocity per drone, body frame -- how a MuJoCo free joint reports it."""
        return _per_body(self.data.qvel, _FREE_JOINT_QVEL)[..., 3:6]


class PartialObsFeatures(NamedTuple):
    positions: jax.Array  # shape: (num_bodies, 3)
    orientations: jax.Array  # shape: (num_bodies, 6)
    velocities: jax.Array  # shape: (num_bodies, 3)
    # How near this drone is to the wall, then to its nearest neighbour. No columns at all unless
    # `observe_proximity`, which keeps the observation of a run that predates the sensors intact.
    proximity: jax.Array  # shape: (num_bodies, 2)


class PrivilegedObsFeatures(NamedTuple):
    positions: jax.Array  # shape: (num_bodies, 3)
    orientations: jax.Array  # shape: (num_bodies, 6)
    velocities: jax.Array  # shape: (num_bodies, 3)
    proximity: jax.Array  # shape: (num_bodies, 2)
    # Flat, in alphabet declaration order: `pos` then `rot`, each normalised by its own domain.
    flat_norm_params: jax.Array


ObsFeatures = PartialObsFeatures | PrivilegedObsFeatures


class PartialObsSpace(spaces.Struct):
    positions: spaces.Box
    orientations: spaces.Box
    velocities: spaces.Box
    proximity: spaces.Box
    shape: "PartialObsSpace.Shape"

    class Shape(eqx.Module):
        positions: tuple[int, ...]
        orientations: tuple[int, ...]
        velocities: tuple[int, ...]
        proximity: tuple[int, ...]

    def __init__(self, **kwargs):
        shapes = jax.tree.map(
            lambda s: s.shape, kwargs, is_leaf=lambda x: isinstance(x, spaces.Space)
        )
        self.shape = PartialObsSpace.Shape(**shapes)
        for k, v in kwargs.items():
            object.__setattr__(self, k, v)


class PrivilegedObsSpace(spaces.Struct):
    positions: spaces.Box
    orientations: spaces.Box
    velocities: spaces.Box
    proximity: spaces.Box
    flat_norm_params: spaces.Box
    shape: "PrivilegedObsSpace.Shape"

    class Shape(eqx.Module):
        positions: tuple[int, ...]
        orientations: tuple[int, ...]
        velocities: tuple[int, ...]
        proximity: tuple[int, ...]
        flat_norm_params: tuple[int, ...]

    def __init__(self, **kwargs):
        shapes = jax.tree.map(
            lambda s: s.shape, kwargs, is_leaf=lambda x: isinstance(x, spaces.Space)
        )
        self.shape = PrivilegedObsSpace.Shape(**shapes)
        for k, v in kwargs.items():
            object.__setattr__(self, k, v)


ObsSpace = PartialObsSpace | PrivilegedObsSpace


class X2DronesEnv(PosesEnv):
    """`PosesEnv`'s alphabet, labelling and world generation, on simulated quadcopters.

    Predicates, target sampling and the reset draw are inherited, and robustness is too unless a
    learned `pos` metric is configured. The overrides are the hooks that touch the body: the spawn
    attitude, the descriptor's expansion into simulator state, the action space, the step, and the
    observation.
    """

    model: mjx.Model
    controller: DroneController
    pos_metric: TimeToGoNet | None
    # Where `materialise` gets its `Data`: the jax impl writes into one zeroed prototype, the warp
    # impl builds each world inside the vmapped reset. The impl not in use leaves its field None.
    _data_prototype: mjx.Data | None
    _make_data: Callable[[], mjx.Data] | None

    default_params = EnvParams(
        max_steps_in_episode=1000,
        exteroception="partial",
        num_bodies=1,
        # Obstacle-course scale, not the parent's manipulator task space. `pos_radius` and
        # `pos_keepout` hold the parent's ratios to the world's half-width (0.20 and 0.55), and
        # with `max_lin_vel` and `dt` the box takes ~20 traversals in the 50 s an episode lasts.
        world_size=20.0,
        pos_margin=0.25,
        spawn_margin=0.25,
        pos_radius=2.0,
        pos_keepout=5.5,
        rot_radius=0.3,
        rot_keepout=0.8,
        dt=0.05,
        # Bounded by stopping distance, not by the controller, which tracks out to 12 m/s. Braking
        # grows superlinearly with speed; above this it exceeds the clearance `spawn_margin` leaves
        # to the walls, so a drone at cruise has states no command can save. Any raise must move
        # `spawn_margin`/`pos_margin` with it.
        max_lin_vel=4.0,
        # Yaw rate. The parent's `1.25 * pi` assumed three rotational degrees of freedom; a
        # quadrotor commands only this one.
        max_ang_vel=2.0,
        sim_substeps=5,
        separation_radius=0.3595,
        observe_proximity=True,
        # One warning horizon in time for both hazards: a drone closes on a wall at ~0.11 m per
        # control step and on another drone at ~0.14, so the sharper field goes on the slower
        # approach. Either sensor then passes 0.25 about a second before the termination it
        # reports, and sits below 0.03 at the median clearance.
        wall_proximity_sharpness=1.0,
        separation_proximity_sharpness=0.75,
        mjx_impl="jax",
        naconmax=0,
        njmax=0,
        warp_worlds=WARP_BUDGET_WORLDS,
    )

    def __init__(
        self,
        params: EnvParams,
        alphabet,
        pos_metric: TimeToGoNet | None = None,
        **kwargs,
    ):
        super().__init__(params, alphabet, **kwargs)
        mj_model = build_model(params.num_bodies)
        expected_dt = mj_model.opt.timestep * params.sim_substeps
        if abs(expected_dt - params.dt) > _DT_TOL:
            raise ValueError(
                f"dt={params.dt} does not divide into sim_substeps={params.sim_substeps} "
                f"physics steps of {mj_model.opt.timestep}s (that is {expected_dt}s). "
                "Set dt to their product."
            )
        naconmax = params.naconmax or _WARP_NACONMAX_PER_WORLD * params.warp_worlds
        njmax = params.njmax or _WARP_NJMAX_PER_DRONE * params.num_bodies
        self.model, self._data_prototype, self._make_data = put_model_and_data_source(
            mj_model, params.mjx_impl, naconmax, njmax
        )
        # Built from one drone, because the mixer and the rigid-body constants are a single
        # drone's; the world repeats the same body, so one controller serves all of them.
        self.controller = DroneController(
            mujoco.MjModel.from_xml_path(str(asset_path(X2_DRONE)))
        )
        # An explicit metric wins over the configured path, so a test can score with a net that
        # is not on disk.
        if pos_metric is None and params.pos_metric_path is not None:
            pos_domain = self.alphabet.spec("pos").args[0]
            pos_metric = load_time_to_go(
                params.pos_metric_path,
                POS_FEATURE_LAYOUT,
                pos_deployment(params, pos_domain),
            )
        self.pos_metric = pos_metric

    @eqx.filter_jit
    @override
    def _sample_body_orientation(
        self, key: jax.Array, domain: Domain, targets: jax.Array
    ) -> jax.Array:
        """Sample one drone's spawn attitude: level, with a uniformly drawn heading.

        Narrows the parent's draw over the whole of SO(3). A quadrotor's roll and pitch are slaved
        to its velocity command, so the only attitude it holds at rest is level, and spawning it
        inverted would ask the controller to recover from a state the task never revisits. Yaw is
        still free, and is still rejected against the rotation targets so a drone cannot start on
        one.
        """
        target_quats = rpy_to_quat(targets)

        def level(heading: jax.Array) -> jax.Array:
            return jnp.stack(
                [
                    jnp.cos(heading / 2),
                    jnp.zeros_like(heading),
                    jnp.zeros_like(heading),
                    jnp.sin(heading / 2),
                ]
            )

        def body_cond(carry):
            key, quat, it = carry
            angles = geodesic_angle(quat, target_quats)
            return jnp.logical_and(
                jnp.any(angles < domain.keepout), it < _MAX_SAMPLING_ITERS
            )

        def body_fn(carry):
            key, _quat, it = carry
            key, sub = jax.random.split(key)
            heading = jax.random.uniform(sub, (), minval=-math.pi, maxval=math.pi)
            return key, level(heading), it + 1

        key_init, key = jax.random.split(key)
        init = level(jax.random.uniform(key_init, (), minval=-math.pi, maxval=math.pi))
        _, quat, _ = lax.while_loop(body_cond, body_fn, (key, init, jnp.int32(0)))
        return quat

    @override
    def select_state[T](self, pred: jax.Array, on_true: T, on_false: T) -> T:
        return mjx_select_state(pred, on_true, on_false)

    @override
    def traj_state(self, state: Any) -> Any:
        return mjx_traj_state(state)

    @override
    def materialise(self, descriptor: ResetDescriptor, params: EnvParams) -> EnvState:
        """Write the drawn poses into the prototype `Data`.

        No pipeline stage runs here. Every field this leaves at its prototype value is recomputed
        from `qpos`/`qvel` by the `mjx.step` at the top of the next step, and nothing between now
        and then reads one: the observation is derived from the free joints, and the propositions
        from the poses they carry.
        """
        qpos = jnp.concatenate(
            [descriptor.positions, descriptor.quats], axis=-1
        ).reshape(-1)
        proto = self._data_prototype if self._make_data is None else self._make_data()
        data = proto.replace(
            qpos=qpos,
            qvel=jnp.zeros_like(proto.qvel),
            ctrl=jnp.zeros_like(proto.ctrl),
            time=jnp.zeros_like(proto.time),
        )
        return EnvState(
            data=data,
            # Seeded from the spawn attitude, so a drone commanded no yaw rate holds the heading it
            # started at rather than turning to an arbitrary reference.
            yaw_ref=yaw(descriptor.quats),
            pred_inst_params=descriptor.pred_inst_params,
        )

    @override
    def _action_space(self, params: EnvParams) -> spaces.Space:
        """One `[vx, vy, vz, yaw_rate]` command per drone, flat: drone 0's, then drone 1's.

        Narrows the parent's 6-D twist. Flat rather than `(num_bodies, 4)` because the actor's
        output width is read off `action_space.shape[0]`, which a 2-D shape would silently make
        `num_bodies`.
        """
        return spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(params.num_bodies * _ACTION_DIM,),
            dtype=jnp.float32,
        )

    @override
    def _step(
        self,
        key: jax.Array,
        state: EnvState,
        action: jax.Array,
        params: EnvParams,
    ) -> tuple[EnvState, jax.Array, jax.Array, dict[Any, Any]]:
        command = jnp.reshape(action, (params.num_bodies, _ACTION_DIM))
        limit = jnp.array(
            [params.max_lin_vel] * 3 + [params.max_ang_vel], dtype=jnp.float32
        )
        command = jnp.clip(command * limit, -limit, limit)

        def one_physics_step(carry, _):
            data, yaw_ref = carry
            qpos = _per_body(data.qpos, _FREE_JOINT_QPOS)
            qvel = _per_body(data.qvel, _FREE_JOINT_QVEL)
            yaw_ref = advance_yaw_ref(
                yaw_ref, command[:, 3], qpos[..., 3:7], self.model.opt.timestep
            )
            ctrl = jax.vmap(self.controller)(
                qpos[..., 3:7], qvel[..., 0:3], qvel[..., 3:6], command, yaw_ref
            )
            data = mjx.step(self.model, data.replace(ctrl=ctrl.reshape(-1)))
            return (data, yaw_ref), None

        (data, yaw_ref), _ = lax.scan(
            one_physics_step,
            (state.data, state.yaw_ref),
            None,
            length=params.sim_substeps,
        )
        next_state = EnvState(
            data=data, yaw_ref=yaw_ref, pred_inst_params=state.pred_inst_params
        )

        # Both terminations are on centres: a drone is its centre everywhere except the crash
        # check, so a hull may overhang a wall, which is accepted.
        positions = next_state.positions
        left_world = jnp.any(self._wall_clearances(positions) < 0.0)
        crashed = self._separation_breached(positions, params)
        reward = jnp.zeros((), dtype=jnp.float32)
        return next_state, reward, jnp.logical_or(left_world, crashed), {}

    def _wall_clearances(self, positions: jax.Array) -> jax.Array:
        """How far each drone is from each wall, in metres, negative once it is outside.

        Per axis rather than reduced, and signed, because the two callers need different
        reductions of the same quantity. Both faces of an axis collapse into the nearer one.
        """
        pos_domain = self.alphabet.spec("pos").args[0]
        return jnp.asarray(pos_domain.high) - jnp.abs(positions)

    def _separation_clearances(
        self, positions: jax.Array, params: EnvParams
    ) -> jax.Array:
        """Every pair of drones' hull clearance in metres, negative once the hulls have touched.

        The diagonal is a drone against its own hull, which is breached by construction; every
        caller excludes it rather than comparing it.
        """
        deltas = positions[:, None, :] - positions[None, :, :]
        distances = jnp.linalg.norm(deltas, axis=-1)
        return distances - 2.0 * params.separation_radius

    def _separation_breached(
        self, positions: jax.Array, params: EnvParams
    ) -> jax.Array:
        """Whether any two drones' hulls have touched.

        A rare catastrophic termination, the analogue of a quadruped falling over; it is not meant
        to bind often, and a non-trivial rate of it is a defect rather than the task working. The
        policy can avoid it -- the observation carries every drone's position.
        """
        off_diagonal = ~jnp.eye(params.num_bodies, dtype=bool)
        clearances = self._separation_clearances(positions, params)
        return jnp.any(jnp.logical_and(clearances < 0.0, off_diagonal))

    def _proximity(self, positions: jax.Array, params: EnvParams) -> jax.Array:
        """Each drone's proximity to the nearest wall and to the nearest other drone.

        Each column is `exp(-k * clearance)` on the clearance whose sign the matching termination
        tests, so a sensor reads exactly 1 at the instant that termination fires and the two
        cannot drift apart. Clearances are clamped at zero first: past the surface there are no
        degrees of dead to report, and the observation stays inside its declared box.

        Composing over walls and over siblings with a max is `exp(-k * nearest clearance)`, so a
        column reports the nearest hazard alone and a third drone cannot inflate it.
        """
        wall = jnp.exp(
            -params.wall_proximity_sharpness
            * jnp.maximum(self._wall_clearances(positions), 0.0)
        )
        pairs = jnp.exp(
            -params.separation_proximity_sharpness
            * jnp.maximum(self._separation_clearances(positions, params), 0.0)
        )
        # Zeroed rather than dropped, so the max over a lone drone's empty set of siblings is 0 --
        # no neighbour anywhere -- rather than an infinite clearance the exponential must absorb.
        off_diagonal = ~jnp.eye(params.num_bodies, dtype=bool)
        return jnp.stack(
            [
                jnp.max(wall, axis=-1),
                jnp.max(jnp.where(off_diagonal, pairs, 0.0), axis=-1),
            ],
            axis=-1,
        )

    @override
    def _observation_space(self, params: EnvParams) -> ObsSpace:
        positions = spaces.Box(
            low=-1.0, high=1.0, shape=(params.num_bodies, 3), dtype=jnp.float32
        )
        orientations = spaces.Box(
            low=-1.0, high=1.0, shape=(params.num_bodies, _SIXD_DIM), dtype=jnp.float32
        )
        velocities = spaces.Box(
            low=-1.0, high=1.0, shape=(params.num_bodies, 3), dtype=jnp.float32
        )
        proximity = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(params.num_bodies, 2 * params.observe_proximity),
            dtype=jnp.float32,
        )
        if params.exteroception == "partial":
            return PartialObsSpace(
                positions=positions,
                orientations=orientations,
                velocities=velocities,
                proximity=proximity,
            )
        elif params.exteroception == "privileged":
            return PrivilegedObsSpace(
                positions=positions,
                orientations=orientations,
                velocities=velocities,
                proximity=proximity,
                flat_norm_params=spaces.Box(
                    low=-1.0,
                    high=1.0,
                    shape=(self.alphabet.flat_param_size,),
                    dtype=jnp.float32,
                ),
            )
        else:
            raise ValueError(f"Unknown exteroception type: {params.exteroception}")

    @override
    def _compute_obs(self, state: EnvState, params: EnvParams) -> ObsFeatures:
        """The parent's features, plus the velocity the parent does not need.

        `PosesEnv`'s action *sets* velocity, so its pose alone is Markov; here the action only
        *commands* one and the drone carries real momentum, which nothing else in the observation
        reports. Velocity is reported in the heading frame, the frame the action is given in.

        The proximity sensors add no information -- every drone's position is already reported and
        the walls are fixed -- only salience: how close the two terminations are, read straight off
        the clearances they fire on.
        """
        pos_domain = self.alphabet.spec("pos").args[0]
        positions_obs = pos_domain.normalize(state.positions)
        orientations_obs = quat_to_sixd(state.quats)
        velocities_obs = (
            rotate_yaw_inverse(yaw(state.quats), state.velocities) / params.max_lin_vel
        )
        proximity_obs = (
            self._proximity(state.positions, params)
            if params.observe_proximity
            else jnp.zeros((params.num_bodies, 0), dtype=jnp.float32)
        )

        if params.exteroception == "partial":
            return PartialObsFeatures(
                positions=positions_obs,
                orientations=orientations_obs,
                velocities=velocities_obs,
                proximity=proximity_obs,
            )
        elif params.exteroception == "privileged":
            return PrivilegedObsFeatures(
                positions=positions_obs,
                orientations=orientations_obs,
                velocities=velocities_obs,
                proximity=proximity_obs,
                flat_norm_params=self.alphabet.flatten_params(
                    self.alphabet.normalize(state.pred_inst_params)
                ),
            )
        else:
            raise ValueError(f"Unknown exteroception type: {params.exteroception}")

    @override
    def compute_robustness(self, state: EnvState, params: EnvParams) -> jax.Array:
        """The hand margins, with `pos` replaced by the learned time-to-go margin when one is set.

        The learned `pos` margin is in seconds; the hand one is in ball-radii. Shaping divides each
        by its own scale, so the two never meet.
        """
        if self.pos_metric is None:
            return super().compute_robustness(state, params)
        pos_domain = self.alphabet.spec("pos").args[0]
        rot_domain = self.alphabet.spec("rot").args[0]
        pos_dists, rot_angles = self._label_distances(state)
        features = pos_features(state, pos_domain, params.max_lin_vel)
        t_hat = jnp.min(jax.vmap(jax.vmap(self.pos_metric))(features), axis=0)
        return self.pack_robustness(
            {
                "pos": time_to_go_margin(t_hat, pos_dists <= pos_domain.tol, params.dt),
                "rot": tolerance_margin(rot_angles, rot_domain.tol),
            }
        )

    @override
    def get_renderer(self, params: EnvParams, **kwargs):
        # Imported here rather than at module scope: the renderer pulls in pygame and opens a
        # window on construction, which a training run has no use for.
        from platoltl.environments.x2_drones_env.renderer import Renderer

        return Renderer(params, self.alphabet, **kwargs)


__all__ = [
    "EnvParams",
    "EnvState",
    "ObsFeatures",
    "ObsSpace",
    "ResetDescriptor",
    "ResetOptions",
    "X2DronesEnv",
    "build_model",
]
