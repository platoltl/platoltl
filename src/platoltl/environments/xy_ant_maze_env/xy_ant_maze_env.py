"""An MJX Ant in a walled maze, with one predicate `xy(x, y)`: the torso is within `goal_radius`.

The LTL policy commands a planar velocity; a pretrained low-level controller (`locomotion`) turns
it into joint torques. Walls are kinematic: after every physics step the torso, a disk of radius
`torso_radius`, is projected out of them (`maze.project_disk`), so the legs never touch a wall and
the MJCF needs no maze geometry.
"""

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, NamedTuple, override

import equinox as eqx
import jax
import jax.numpy as jnp
import mujoco
import numpy as np

from platoltl.environments import environment, spaces
from platoltl.environments.assets import ANT, asset_path
from platoltl.environments.environment import ResetOptions
from platoltl.environments.go1_rgb_zone_env.locomotion import yaw
from platoltl.environments.learned_robustness import (
    TimeToGoNet,
    load_time_to_go,
    time_to_go_margin,
)
from platoltl.environments.mjx_utils import (
    mjx_select_state,
    mjx_traj_state,
    put_model_and_data_source,
)
from platoltl.environments.param_sampling import draw_with_pins
from platoltl.environments.predicates import Alphabet, Domain, FixedParams, PredicateSpec
from platoltl.environments.robustness import tolerance_margin
from platoltl.environments.xy_ant_maze_env import maze
from platoltl.environments.xy_ant_maze_env.locomotion import (
    LowLevelController,
    ZeroTorqueController,
    fallen,
    heading_rotation,
    load_controller,
    proprioception,
)
from platoltl.environments.xy_ant_maze_env.xy_metric import (
    XY_FEATURE_LAYOUT,
    xy_deployment,
    xy_features,
)
from platoltl.utils.mjx_quiet import mjx

# Tolerance on `dt == timestep * sim_substeps * control_substeps`, which compares declared constants.
_DT_TOL = 1e-9
_MAX_SPAWN_ITERS = 1000
_COMMAND_FRAMES = ("world", "body")


@dataclass(frozen=True)
class EnvParams(environment.EnvParams):
    # Integration step, overriding the MJCF's own so the rate chain is declared in one place.
    timestep: float
    # Physics steps per controller step, and controller steps per `dt`.
    sim_substeps: int
    control_substeps: int
    dt: float
    # "world": the action is a world-frame planar velocity, re-expressed in the torso's heading
    # frame at every controller step with zero turn rate. "body": the action is a heading-frame
    # (v_x, v_y, omega) held over the task step.
    command_frame: str
    # Command envelope, m/s and rad/s. The planar command is clipped to a disk of `max_lin_vel`.
    max_lin_vel: float
    max_ang_vel: float
    # Radius of the disk the torso centre is kept out of the walls by, in metres.
    torso_radius: float
    # `xy` tolerance and the separation between two goals, in metres.
    goal_radius: float
    goal_keepout: float
    # Minimum wall clearance of a drawn goal and of the spawn point, in metres.
    goal_wall_clearance: float
    spawn_wall_clearance: float
    # Wall range finder: ray count and the range a ray reads at most, in metres.
    num_rays: int
    ray_range: float
    # Controller weights written by `scripts/train/pretrain_controller.py`, relative to `DATA_DIR`.
    # Unset applies zero torque, which tracks no command, so a task is not learnable.
    controller_path: str | None = None
    # Learned `xy` robustness artifact written by `scripts/train/pretrain_robustness.py`, relative
    # to `DATA_DIR`. Unset uses the Euclidean margin. Loading refuses an artifact collected under a
    # different `command_frame`, controller or geometry.
    xy_metric_path: str | None = None


class ResetDescriptor(eqx.Module):
    """What a reset draws and the curriculum banks: the starting pose and the goals.

    Holds no `mjx.Data`; `materialise` rebuilds it, and the Ant always starts at rest.
    """

    qpos: jax.Array  # shape: (nq,)
    pred_inst_params: tuple


class EnvState(eqx.Module):
    data: mjx.Data
    # The last command in the action's frame, padded to (v_x, v_y, omega); omega is 0 under "world".
    command: jax.Array  # shape: (3,)
    # The controller's last output, which its own observation reads back.
    last_action: jax.Array  # shape: (8,)
    # `.xy.xy_0`, shape (count("xy"), 2): the goal points.
    pred_inst_params: tuple

    # All three index the last axis, so they read the same off a single state and off a stack.

    @property
    def position(self) -> jax.Array:
        return self.data.qpos[..., 0:2]

    @property
    def angle(self) -> jax.Array:
        return yaw(self.data.qpos[..., 3:7])

    @property
    def height(self) -> jax.Array:
        return self.data.qpos[..., 2]


class PartialObsFeatures(NamedTuple):
    position: jax.Array  # (2,) normalised by the `xy` domain
    heading: jax.Array  # (2,) cos, sin of yaw
    velocity: jax.Array  # (2,) planar, in the command frame, / max_lin_vel
    yaw_rate: jax.Array  # (1,) / max_ang_vel
    rays: jax.Array  # (num_rays,) wall distance / ray_range


class PrivilegedObsFeatures(NamedTuple):
    position: jax.Array
    heading: jax.Array
    velocity: jax.Array
    yaw_rate: jax.Array
    rays: jax.Array
    flat_norm_params: jax.Array


ObsFeatures = PartialObsFeatures | PrivilegedObsFeatures


class PartialObsSpace(spaces.Struct):
    position: spaces.Box
    heading: spaces.Box
    velocity: spaces.Box
    yaw_rate: spaces.Box
    rays: spaces.Box
    shape: "PartialObsSpace.Shape"

    class Shape(eqx.Module):
        position: tuple[int, ...]
        heading: tuple[int, ...]
        velocity: tuple[int, ...]
        yaw_rate: tuple[int, ...]
        rays: tuple[int, ...]

    def __init__(self, **kwargs):
        shapes = jax.tree.map(
            lambda s: s.shape, kwargs, is_leaf=lambda x: isinstance(x, spaces.Space)
        )
        self.shape = PartialObsSpace.Shape(**shapes)
        for k, v in kwargs.items():
            object.__setattr__(self, k, v)


class PrivilegedObsSpace(spaces.Struct):
    position: spaces.Box
    heading: spaces.Box
    velocity: spaces.Box
    yaw_rate: spaces.Box
    rays: spaces.Box
    flat_norm_params: spaces.Box
    shape: "PrivilegedObsSpace.Shape"

    class Shape(eqx.Module):
        position: tuple[int, ...]
        heading: tuple[int, ...]
        velocity: tuple[int, ...]
        yaw_rate: tuple[int, ...]
        rays: tuple[int, ...]
        flat_norm_params: tuple[int, ...]

    def __init__(self, **kwargs):
        shapes = jax.tree.map(
            lambda s: s.shape, kwargs, is_leaf=lambda x: isinstance(x, spaces.Space)
        )
        self.shape = PrivilegedObsSpace.Shape(**shapes)
        for k, v in kwargs.items():
            object.__setattr__(self, k, v)


ObsSpace = PartialObsSpace | PrivilegedObsSpace


def draw_goals(
    key: jax.Array,
    alphabet: Alphabet,
    wall_clearance: float,
    fixed: Mapping[str, FixedParams] | None = None,
) -> tuple:
    """Draw the `xy` goals, honouring `fixed`, each at least `wall_clearance` from every wall.

    The one goal draw, shared by a sampler-less reset and the curriculum and eval samplers. Fully
    pinned goals bypass the clearance test.
    """
    fixed = fixed or {}
    goals = draw_with_pins(
        key,
        alphabet.spec("xy").args[0],
        alphabet.count("xy"),
        fixed.get("xy"),
        accept=lambda p: maze.clearance(p) >= wall_clearance,
        what="maze goals",
    )
    return alphabet.build_params(xy={"xy_0": goals})


def _clip_norm(v: jax.Array, max_norm: float) -> jax.Array:
    norm = jnp.linalg.norm(v)
    return v * jnp.minimum(1.0, max_norm / jnp.maximum(norm, 1e-9))


class XYAntMazeEnv(
    environment.Environment[
        EnvState, ResetDescriptor, EnvParams, ObsFeatures, ResetOptions, ObsSpace
    ]
):
    model: mjx.Model
    controller: LowLevelController
    xy_metric: TimeToGoNet | None
    _data_prototype: mjx.Data | None
    _make_data: Callable[[], mjx.Data] | None
    _home_qpos: jax.Array
    _default_pose: jax.Array

    default_params = EnvParams(
        max_steps_in_episode=1000,
        exteroception="partial",
        timestep=0.01,
        sim_substeps=2,
        control_substeps=5,
        dt=0.1,
        command_frame="world",
        max_lin_vel=2.0,
        max_ang_vel=1.5,
        torso_radius=0.6,
        goal_radius=0.5,
        goal_keepout=4.0,
        goal_wall_clearance=1.0,
        spawn_wall_clearance=1.0,
        num_rays=16,
        ray_range=12.0,
    )

    def __init__(
        self,
        params: EnvParams,
        alphabet: Alphabet,
        controller: LowLevelController | None = None,
        xy_metric: TimeToGoNet | None = None,
    ):
        super().__init__(params, alphabet)
        if params.command_frame not in _COMMAND_FRAMES:
            raise ValueError(
                f"Unknown command_frame {params.command_frame!r}; expected one of "
                f"{_COMMAND_FRAMES}."
            )
        mj_model = mujoco.MjModel.from_xml_path(str(asset_path(ANT)))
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
        self.model, self._data_prototype, self._make_data = put_model_and_data_source(
            mj_model, "jax", 0, 0
        )
        self._home_qpos = jnp.asarray(mj_model.key_qpos[0], dtype=jnp.float32)
        self._default_pose = self._home_qpos[7:]
        # An explicit controller wins over the configured path, so a test or a probe can drive
        # the env without a trained artifact on disk.
        if controller is None and params.controller_path is not None:
            controller = load_controller(
                params.controller_path,
                params.max_lin_vel,
                params.max_ang_vel,
                control_dt,
            )
        self.controller = controller or ZeroTorqueController()
        # An explicit metric wins over the configured path, as for the controller.
        if xy_metric is None and params.xy_metric_path is not None:
            xy_metric = load_time_to_go(
                params.xy_metric_path,
                XY_FEATURE_LAYOUT,
                xy_deployment(params, self.alphabet.spec("xy").args[0]),
            )
        self.xy_metric = xy_metric

    @staticmethod
    @override
    def predicate_specs(params: EnvParams) -> tuple[PredicateSpec, ...]:
        """One artificial predicate, `xy(x, y)`, over the maze interior; `cap=1`, one torso."""
        xy = Domain(
            "xy",
            dim=2,
            low=tuple(float(v) for v in maze.INTERIOR_LOW),
            high=tuple(float(v) for v in maze.INTERIOR_HIGH),
            tol=params.goal_radius,
            margin=0.0,
            keepout=params.goal_keepout,
        )
        return (PredicateSpec("xy", (xy,), cap=1),)

    @override
    def _observation_space(self, params: EnvParams) -> ObsSpace:
        fields = {
            "position": spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=jnp.float32),
            "heading": spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=jnp.float32),
            "velocity": spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=jnp.float32),
            "yaw_rate": spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=jnp.float32),
            "rays": spaces.Box(
                low=0.0, high=1.0, shape=(params.num_rays,), dtype=jnp.float32
            ),
        }
        if params.exteroception == "partial":
            return PartialObsSpace(**fields)
        if params.exteroception == "privileged":
            return PrivilegedObsSpace(
                **fields,
                flat_norm_params=spaces.Box(
                    low=-1.0,
                    high=1.0,
                    shape=(self.alphabet.flat_param_size,),
                    dtype=jnp.float32,
                ),
            )
        raise ValueError(
            f"Unknown exteroception {params.exteroception!r}; expected 'partial' or "
            "'privileged'."
        )

    @override
    def _action_space(self, params: EnvParams) -> spaces.Space:
        """World frame: (v_x, v_y). Body frame: (v_x, v_y, omega). Both in [-1, 1] per axis."""
        dim = 2 if params.command_frame == "world" else 3
        return spaces.Box(low=-1.0, high=1.0, shape=(dim,), dtype=jnp.float32)

    @eqx.filter_jit
    @override
    def _sample_reset(
        self,
        key: jax.Array,
        descriptor: ResetDescriptor | None,
        params: EnvParams,
        options: ResetOptions | None = None,
    ) -> ResetDescriptor:
        key_goals, key_spawn, key_heading = jax.random.split(key, 3)
        if (
            descriptor is not None
            and getattr(descriptor, "pred_inst_params", None) is not None
        ):
            pred_inst_params = descriptor.pred_inst_params
        else:
            pred_inst_params = draw_goals(
                key_goals, self.alphabet, params.goal_wall_clearance
            )

        spawn = self._sample_spawn(key_spawn, pred_inst_params.xy.xy_0, params)
        heading = jax.random.uniform(key_heading, (), minval=-jnp.pi, maxval=jnp.pi)
        qpos = self._home_qpos.at[0:2].set(spawn)
        qpos = qpos.at[3:7].set(
            jnp.array(
                [jnp.cos(heading / 2), 0.0, 0.0, jnp.sin(heading / 2)],
                dtype=jnp.float32,
            )
        )
        return ResetDescriptor(qpos=qpos, pred_inst_params=pred_inst_params)

    def _sample_spawn(
        self, key: jax.Array, goals: jax.Array, params: EnvParams
    ) -> jax.Array:
        """Uniform over the interior, at least `spawn_wall_clearance` from walls and
        `goal_keepout` from every goal.

        Returns the last proposal if none passes within the iteration budget.
        """
        low, high = jnp.asarray(maze.INTERIOR_LOW), jnp.asarray(maze.INTERIOR_HIGH)
        domain = self.alphabet.spec("xy").args[0]

        def ok(p):
            far = jnp.all(domain.distance(goals, p) >= params.goal_keepout)
            return far & (maze.clearance(p) >= params.spawn_wall_clearance)

        def cond(carry):
            _, p, it = carry
            return ~ok(p) & (it < _MAX_SPAWN_ITERS)

        def body(carry):
            key, _, it = carry
            key, sub = jax.random.split(key)
            return key, jax.random.uniform(sub, (2,), minval=low, maxval=high), it + 1

        key, sub = jax.random.split(key)
        init = jax.random.uniform(sub, (2,), minval=low, maxval=high)
        _, p, _ = jax.lax.while_loop(cond, body, (key, init, jnp.int32(0)))
        return p

    @override
    def _cheap_reset(
        self,
        key: jax.Array,
        state: EnvState,
        params: EnvParams,
        options: ResetOptions | None = None,
    ) -> EnvState:
        raise NotImplementedError("Cheap reset is not implemented for XYAntMazeEnv.")

    @override
    def select_state[T](self, pred: jax.Array, on_true: T, on_false: T) -> T:
        return mjx_select_state(pred, on_true, on_false)

    @override
    def traj_state(self, state: Any) -> Any:
        return mjx_traj_state(state)

    @override
    def materialise(self, descriptor: ResetDescriptor, params: EnvParams) -> EnvState:
        """Write the drawn pose into the prototype `Data`; the next `mjx.step` derives the rest."""
        proto = self._data_prototype if self._make_data is None else self._make_data()
        data = proto.replace(
            qpos=descriptor.qpos,
            qvel=jnp.zeros_like(proto.qvel),
            ctrl=jnp.zeros_like(proto.ctrl),
            time=jnp.zeros_like(proto.time),
        )
        return EnvState(
            data=data,
            command=jnp.zeros(3, dtype=jnp.float32),
            last_action=jnp.zeros_like(self._default_pose),
            pred_inst_params=descriptor.pred_inst_params,
        )

    def _command(self, action: jax.Array, params: EnvParams) -> jax.Array:
        """The action scaled into the command envelope, as (v_x, v_y, omega) in its own frame."""
        planar = _clip_norm(action[0:2] * params.max_lin_vel, params.max_lin_vel)
        if params.command_frame == "world":
            omega = jnp.zeros((), dtype=planar.dtype)
        else:
            omega = jnp.clip(
                action[2] * params.max_ang_vel, -params.max_ang_vel, params.max_ang_vel
            )
        return jnp.concatenate([planar, omega[None]])

    @override
    def _step(
        self,
        key: jax.Array,
        state: EnvState,
        action: jax.Array,
        params: EnvParams,
    ) -> tuple[EnvState, jax.Array, jax.Array, dict[Any, Any]]:
        command = self._command(action, params)

        def one_physics_step(data, _):
            data = mjx.step(self.model, data)
            p, v = maze.project_disk(
                data.qpos[0:2], data.qvel[0:2], params.torso_radius
            )
            data = data.replace(
                qpos=data.qpos.at[0:2].set(p), qvel=data.qvel.at[0:2].set(v)
            )
            return data, None

        def one_control_step(carry, _):
            data, last_action = carry
            if params.command_frame == "world":
                planar = heading_rotation(yaw(data.qpos[3:7])) @ command[0:2]
                body_command = jnp.concatenate([planar, command[2:3]])
            else:
                body_command = command
            ctrl = jnp.clip(
                self.controller(
                    proprioception(data, self._default_pose, last_action, body_command)
                ),
                -1.0,
                1.0,
            )
            data, _ = jax.lax.scan(
                one_physics_step,
                data.replace(ctrl=ctrl),
                None,
                length=params.sim_substeps,
            )
            return (data, ctrl), None

        (data, last_action), _ = jax.lax.scan(
            one_control_step,
            (state.data, state.last_action),
            None,
            length=params.control_substeps,
        )
        next_state = EnvState(
            data=data,
            command=command,
            last_action=last_action,
            pred_inst_params=state.pred_inst_params,
        )
        position = next_state.position
        left = jnp.any(position < jnp.asarray(maze.INTERIOR_LOW)) | jnp.any(
            position > jnp.asarray(maze.INTERIOR_HIGH)
        )
        terminated = left | fallen(data.qpos)
        return next_state, jnp.zeros((), dtype=jnp.float32), terminated, {}

    @override
    def _compute_obs(self, state: EnvState, params: EnvParams) -> ObsFeatures:
        angle = state.angle
        velocity = state.data.qvel[0:2]
        ray_angles = jnp.linspace(0.0, 2 * jnp.pi, params.num_rays, endpoint=False)
        if params.command_frame == "body":
            velocity = heading_rotation(angle) @ velocity
            ray_angles = ray_angles + angle
        features = {
            "position": self.alphabet.spec("xy").args[0].normalize(state.position),
            "heading": jnp.stack([jnp.cos(angle), jnp.sin(angle)]),
            "velocity": velocity / params.max_lin_vel,
            "yaw_rate": (state.data.qvel[5] / params.max_ang_vel).reshape(1),
            "rays": maze.ray_distances(state.position, ray_angles, params.ray_range)
            / params.ray_range,
        }
        if params.exteroception == "partial":
            return PartialObsFeatures(**features)
        if params.exteroception == "privileged":
            return PrivilegedObsFeatures(
                **features,
                flat_norm_params=self.alphabet.flatten_params(
                    self.alphabet.normalize(state.pred_inst_params)
                ),
            )
        raise ValueError(
            f"Unknown exteroception {params.exteroception!r}; expected 'partial' or "
            "'privileged'."
        )

    def _goal_distances(self, state: EnvState) -> jax.Array:
        """Torso-centre distance to each goal, shape (count("xy"),)."""
        domain = self.alphabet.spec("xy").args[0]
        return domain.distance(state.pred_inst_params.xy.xy_0, state.position)

    @override
    def compute_propositions(self, state: EnvState, params: EnvParams) -> jax.Array:
        tol = self.alphabet.spec("xy").args[0].tol
        return self.pack_propositions({"xy": self._goal_distances(state) <= tol})

    @override
    def compute_robustness(self, state: EnvState, params: EnvParams) -> jax.Array:
        """The Euclidean margin in metres, or with `xy_metric` set the time-to-go margin in seconds."""
        tol = self.alphabet.spec("xy").args[0].tol
        dists = self._goal_distances(state)
        if self.xy_metric is None:
            return self.pack_robustness({"xy": tolerance_margin(dists, tol)})
        t_hat = jax.vmap(self.xy_metric)(xy_features(self, state, params))
        return self.pack_robustness(
            {"xy": time_to_go_margin(t_hat, dists <= tol, params.dt)}
        )

    @override
    def get_renderer(self, params: EnvParams, **kwargs):
        raise NotImplementedError(
            "XYAntMazeEnv has no renderer; use plot_trajectories for a top-down view."
        )

    @override
    def plot_trajectories(
        self,
        trajs: EnvState,
        lengths: jax.Array,
        params: EnvParams,
        **plotting_kwargs,
    ) -> None:
        """Top-down plot per episode: walls, goal balls with their indices, and the torso path.

        Keyword arguments: `num_cols`, `num_rows`, and `save` (writes `plots/`).
        """
        import os

        import matplotlib.patches as mpatches
        import matplotlib.pyplot as plt

        num_episodes = int(lengths.shape[0])
        num_cols = plotting_kwargs.get("num_cols", min(4, num_episodes))
        num_rows = plotting_kwargs.get("num_rows", math.ceil(num_episodes / num_cols))
        positions = np.asarray(trajs.position)
        goals = np.asarray(trajs.pred_inst_params.xy.xy_0[:, 0])
        fig = plt.figure(figsize=(6 * num_cols, 4.5 * num_rows))
        for e in range(num_episodes):
            ax = fig.add_subplot(num_rows, num_cols, e + 1)
            for lo, hi in zip(maze.WALL_LO, maze.WALL_HI, strict=True):
                ax.add_patch(
                    mpatches.Rectangle(lo, *(hi - lo), facecolor="0.3", edgecolor="0.3")
                )
            for g, goal in enumerate(goals[e]):
                ax.add_patch(
                    mpatches.Circle(
                        goal, params.goal_radius, color="tab:blue", alpha=0.6
                    )
                )
                ax.annotate(str(g), goal, ha="center", va="center", color="white")
            path = positions[e, : int(lengths[e])]
            if len(path):
                ax.plot(path[:, 0], path[:, 1], color="tab:green", linewidth=2)
                ax.plot(*path[0], marker="D", color="tab:orange")
            ax.set_xlim(-maze.X_HALF, maze.X_HALF)
            ax.set_ylim(-maze.Y_HALF, maze.Y_HALF)
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
        plt.tight_layout()
        if plotting_kwargs.get("save", False):
            os.makedirs("plots", exist_ok=True)
            plt.savefig("plots/trajectories_xy_ant_maze_env.png")
        plt.show()
