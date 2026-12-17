"""A 3D renderer for the Franka cubes environment, blitting MuJoCo frames into pygame.

MuJoCo renders offscreen and the frame is blitted, rather than MuJoCo owning the window, so the
environment keeps the shared render loop: teleop, reset, screenshots and the proposition and
reach-avoid debug overlay all come from `BaseRenderer`.

`pos` targets are drawn where they are, as a ball at their own tolerance; `rot` targets live in
abstract SO(3), so they are drawn as reference triads anchored in a row above the workspace; and a
`has` target is a colour, so it is drawn as a swatch in a row of its own. Whichever form a target
takes, it is red while unsatisfied and green while it holds, read from the environment's labeller.

Cube colours come from the state rather than the model, so they are written into `geom_rgba` each
frame.
"""

import os
from typing import override

import jax
import jax.numpy as jnp
import mujoco
import numpy as np

from platoltl.environments.franka_cubes_env.franka_cubes_env import (
    EnvParams,
    EnvState,
    FrankaCubesEnv,
    ObsFeatures,
    PrivilegedObsFeatures,
    ResetOptions,
    build_model,
)
from platoltl.environments.renderer.renderer import (
    ContinuousTimeRenderer,
    camera_position,
    satisfied_instances,
    view_setbacks,
)
from platoltl.utils.pygame_quiet import pygame
from platoltl.utils.rotation import rpy_to_matrix

# Targets: red until the grasp centre satisfies them, green while it does.
_UNSAT_RGBA = np.array([0.70, 0.24, 0.24, 0.18], dtype=np.float32)
_SAT_RGBA = np.array([0.24, 0.70, 0.35, 0.30], dtype=np.float32)

# Body-axis colours for the orientation triads: x=red, y=green, z=blue.
_AXIS_RGBA = np.array(
    [[0.85, 0.20, 0.20, 1.0], [0.20, 0.75, 0.25, 1.0], [0.25, 0.35, 0.90, 1.0]],
    dtype=np.float32,
)
_TRIAD_ARM = 0.06
_TRIAD_WIDTH = 0.006

# Both abstract overlays hang as rows in the plane beyond the workspace, centred on the arm's own
# y=0: clear of the arm at full reach, so neither occludes a `pos` sphere nor is occluded.
_OVERLAY_X = 0.55
_TRIAD_Z = 0.72
_TRIAD_PITCH = 0.17
_SWATCH_Z = 0.88
_SWATCH_PITCH = 0.13

# A swatch is the colour itself, so what a task names is legible without matching numbers to cubes.
# Wide enough against `_SWATCH_HALO_RADIUS` that the colour, not the halo ring, is what it shows.
_SWATCH_RADIUS = 0.032

# A `rot` triad and a `has` swatch carry their truth as an opaque halo sitting behind them, since
# a translucent shell over a swatch tints the very colour that swatch exists to name. Each radius
# stays under half its row's pitch, so the halos of neighbouring instances never merge; a triad's
# is the smaller, since it backs an origin the arms radiate from rather than ringing a sphere.
_HALO_UNSAT_RGBA = np.array([0.72, 0.26, 0.26, 1.0], dtype=np.float32)
_HALO_SAT_RGBA = np.array([0.24, 0.70, 0.35, 1.0], dtype=np.float32)
_TRIAD_HALO_RADIUS = 0.028
_SWATCH_HALO_RADIUS = 0.042
_HALO_SETBACK = 0.030


def _row_origins(count: int, height: float, pitch: float) -> np.ndarray:
    """`count` evenly spaced points along y at `height`, centred on y=0."""
    offsets = (np.arange(count) - (count - 1) / 2) * pitch
    return np.stack(
        [np.full(count, _OVERLAY_X), offsets, np.full(count, height)], axis=-1
    )


def _add_geom(scene: mujoco.MjvScene, **kwargs) -> bool:
    """Append one decoration geom to an already-updated scene; False if the scene is full."""
    if scene.ngeom >= scene.maxgeom:
        return False
    mujoco.mjv_initGeom(scene.geoms[scene.ngeom], **kwargs)
    scene.ngeom += 1
    return True


def _label(scene: mujoco.MjvScene, text: str) -> None:
    """Label the geom just appended. `mjv_initGeom` clears the label, so it is set afterwards."""
    scene.geoms[scene.ngeom - 1].label = text


def _draw_shell(
    scene: mujoco.MjvScene,
    centre: np.ndarray,
    radius: float,
    satisfied: bool,
    text: str,
) -> None:
    """A translucent sphere around one target, carrying its truth and its instance label."""
    if _add_geom(
        scene,
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        size=np.array([radius, 0.0, 0.0]),
        pos=np.asarray(centre, dtype=np.float64),
        mat=np.eye(3).flatten(),
        rgba=_SAT_RGBA if satisfied else _UNSAT_RGBA,
    ):
        _label(scene, text)


def _draw_halo(
    scene: mujoco.MjvScene,
    centre: np.ndarray,
    radius: float,
    satisfied: bool,
    text: str,
) -> None:
    """An opaque sphere set back behind one marker, carrying its truth and its instance label.

    `centre` is the marker's own position already offset away from the camera, so the marker
    draws over the halo and only a ring of it shows.
    """
    if _add_geom(
        scene,
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        size=np.array([radius, 0.0, 0.0]),
        pos=np.asarray(centre, dtype=np.float64),
        mat=np.eye(3).flatten(),
        rgba=_HALO_SAT_RGBA if satisfied else _HALO_UNSAT_RGBA,
    ):
        _label(scene, text)


def _draw_spheres(
    scene: mujoco.MjvScene, centres: np.ndarray, satisfied: np.ndarray, radius: float
) -> None:
    """One shell per `pos` target, at the target's own tolerance radius."""
    for i, (centre, sat) in enumerate(zip(centres, satisfied, strict=True)):
        _draw_shell(scene, centre, radius, sat, f"P{i}")


def _draw_triad(
    scene: mujoco.MjvScene, origin: np.ndarray, rot_matrix: np.ndarray
) -> None:
    """Three capsules along the columns of `rot_matrix`, which are the body axes in world frame."""
    for axis in range(3):
        if not _add_geom(
            scene,
            type=mujoco.mjtGeom.mjGEOM_CAPSULE,
            size=np.zeros(3),
            pos=np.zeros(3),
            mat=np.eye(3).flatten(),
            rgba=_AXIS_RGBA[axis],
        ):
            return
        mujoco.mjv_connector(
            scene.geoms[scene.ngeom - 1],
            mujoco.mjtGeom.mjGEOM_CAPSULE,
            _TRIAD_WIDTH,
            origin,
            origin + rot_matrix[:, axis] * _TRIAD_ARM,
        )


def _draw_triads(
    scene: mujoco.MjvScene,
    rot_matrices: np.ndarray,
    satisfied: np.ndarray,
    origins: np.ndarray,
    halo_origins: np.ndarray,
) -> None:
    """One axis triad per `rot` target, against a halo holding whether the target is met."""
    for i, (matrix, origin, halo, sat) in enumerate(
        zip(rot_matrices, origins, halo_origins, satisfied, strict=True)
    ):
        _draw_halo(scene, halo, _TRIAD_HALO_RADIUS, sat, f"R{i}")
        _draw_triad(scene, origin, matrix)


def _draw_swatches(
    scene: mujoco.MjvScene,
    colours: np.ndarray,
    satisfied: np.ndarray,
    origins: np.ndarray,
    halo_origins: np.ndarray,
) -> None:
    """One opaque sphere per `has` target in the colour it names, against its truth halo."""
    for i, (rgb, origin, halo, sat) in enumerate(
        zip(colours, origins, halo_origins, satisfied, strict=True)
    ):
        _draw_halo(scene, halo, _SWATCH_HALO_RADIUS, sat, f"H{i}")
        if not _add_geom(
            scene,
            type=mujoco.mjtGeom.mjGEOM_SPHERE,
            size=np.array([_SWATCH_RADIUS, 0.0, 0.0]),
            pos=origin,
            mat=np.eye(3).flatten(),
            rgba=np.concatenate([np.asarray(rgb, dtype=np.float32), [1.0]]),
        ):
            return


class Renderer(ContinuousTimeRenderer[ObsFeatures, ResetOptions]):
    def __init__(
        self,
        env: FrankaCubesEnv,
        params: EnvParams,
        screen_size: int = 800,
        camera_elevation: float = -20.0,
        camera_azimuth: float = 135.0,
    ):
        # SDL presents the window through an OpenGL context of its own, which MuJoCo's context
        # displaces when it renders, leaving the window blank. Software presentation is immune,
        # and SDL reads the hint when the window is created, so it is set before `super()`.
        os.environ.setdefault("SDL_FRAMEBUFFER_ACCELERATION", "0")
        super().__init__("Franka Cubes Environment", env.alphabet, screen_size)

        # Held so a target's truth comes from the labeller rather than a second derivation here.
        self._env = env
        self._params = params
        self._num_cubes = params.num_colors * params.cubes_per_color
        self._grip_open = True
        self._model = build_model(
            self._num_cubes,
            params.grip_force,
            params.cube_condim,
            params.cube_friction,
            params.pad_friction,
            params.freeze_grasped_cube,
        )
        self._model.vis.global_.offwidth = max(
            self._model.vis.global_.offwidth, screen_size
        )
        self._model.vis.global_.offheight = max(
            self._model.vis.global_.offheight, screen_size
        )
        self._data = mujoco.MjData(self._model)
        # Cube colours are drawn per episode, so the geoms carrying them are found once here and
        # rewritten each frame from the state.
        self._cube_geoms = [
            mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_GEOM, f"cube{i}_geom")
            for i in range(self._num_cubes)
        ]
        try:
            self._renderer = mujoco.Renderer(
                self._model, height=screen_size, width=screen_size
            )
        except mujoco.FatalError as error:
            raise RuntimeError(
                "MuJoCo could not create a rendering context. Its backend is fixed when "
                "`mujoco` is imported, so export MUJOCO_GL=egl before starting the process "
                "if this machine has no display."
            ) from error

        self._camera = mujoco.MjvCamera()
        self._camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        self._camera.lookat[:] = (0.5, 0.0, 0.25)
        self._camera.distance = 1.8
        self._camera.azimuth = camera_azimuth
        self._camera.elevation = camera_elevation

        # Both abstract rows and their halos are fixed in the world, so they are laid out once.
        eye = camera_position(
            self._camera.lookat,
            self._camera.distance,
            camera_azimuth,
            camera_elevation,
        )
        self._triad_origins = _row_origins(
            env.alphabet.count("rot"), _TRIAD_Z, _TRIAD_PITCH
        )
        self._swatch_origins = _row_origins(
            env.alphabet.count("has"), _SWATCH_Z, _SWATCH_PITCH
        )
        self._triad_halos = self._triad_origins + view_setbacks(
            self._triad_origins, eye, _HALO_SETBACK
        )
        self._swatch_halos = self._swatch_origins + view_setbacks(
            self._swatch_origins, eye, _HALO_SETBACK
        )

    @override
    def render_with_interpolation(
        self,
        state: EnvState,
        previous_state: EnvState,  # noqa: ARG002
        obs: ObsFeatures | None,  # noqa: ARG002
        alpha: float,  # noqa: ARG002
    ):
        """Render the current state.

        Ignores `alpha`: the arm's joints move by at most `max_joint_step` per control step, which
        is already short enough to read as continuous.
        """
        self._data.qpos[:] = np.asarray(state.data.qpos)
        for geom, rgb in zip(self._cube_geoms, state.cube_rgbs, strict=True):
            self._model.geom_rgba[geom, :3] = np.asarray(rgb)
        mujoco.mj_forward(self._model, self._data)

        # The drawn sphere IS the labelling tolerance, so it reads the same domain the labeller
        # does rather than an `EnvParams` field that happens to hold the same number.
        pos_domain = self._alphabet.spec("pos").args[0]
        centres = np.asarray(state.pred_inst_params.pos.pos_0)
        rot_matrices = np.asarray(rpy_to_matrix(state.pred_inst_params.rot.rot_0))

        self._renderer.update_scene(self._data, camera=self._camera)
        scene = self._renderer.scene
        _draw_spheres(
            scene,
            centres,
            satisfied_instances(self._env, state, self._params, "pos"),
            pos_domain.tol,
        )
        _draw_triads(
            scene,
            rot_matrices,
            satisfied_instances(self._env, state, self._params, "rot"),
            self._triad_origins,
            self._triad_halos,
        )
        _draw_swatches(
            scene,
            np.asarray(state.pred_inst_params.has.rgb_0),
            satisfied_instances(self._env, state, self._params, "has"),
            self._swatch_origins,
            self._swatch_halos,
        )
        # pygame indexes surfaces (x, y); a rendered frame is (row, column).
        frame = pygame.surfarray.make_surface(self._renderer.render().swapaxes(0, 1))
        self._screen.blit(frame, (0, 0))
        pygame.display.flip()

    @override
    def _format_obs(self, obs: ObsFeatures) -> str:
        lines = [f"Type: {type(obs).__name__}\n"]
        with jnp.printoptions(precision=2, suppress=True):
            lines.append(f"  arm: {obs.arm}\n")
            lines.append(f"  command: {obs.command}\n")
            for i, row in enumerate(obs.cubes):
                lines.append(f"  cube {i}: {row}\n")
            lines.append(f"  detected: {obs.detected}\n")
            if isinstance(obs, PrivilegedObsFeatures):
                # One packed vector, split back by the alphabet that packed it -- the exact inverse
                # of `_compute_obs`'s pack, not a second hand-written offset.
                params = self._alphabet.unflatten_params(obs.flat_norm_params)
                for name, values in (
                    ("positions", params.pos.pos_0),
                    ("rotations", params.rot.rot_0),
                    ("colours", params.has.rgb_0),
                ):
                    lines.append(f"  {name}:\n")
                    for i, row in enumerate(values):
                        lines.append(f"    [{i}]: {row}\n")
        return "".join(lines)

    @override
    def get_action(
        self, keys: pygame.key.ScancodeWrapper
    ) -> tuple[jax.Array, jax.Array]:
        """Pose increment on the commanded grasp centre, and the gripper request.

        W/S=+-x, E/D=+-y, R/F=+-z; T/G=+-roll, Y/H=+-pitch, U/J=+-yaw. Space closes the gripper,
        C opens it; the last of the two pressed wins and the choice persists between frames, since
        the request is a state and holding a key down would otherwise be the only way to keep a
        cube. The environment's dwell decides when a change of request takes effect.
        """
        if keys[pygame.K_SPACE]:
            self._grip_open = False
        elif keys[pygame.K_c]:
            self._grip_open = True

        pose = np.array(
            [
                float(keys[pygame.K_w]) - float(keys[pygame.K_s]),
                float(keys[pygame.K_e]) - float(keys[pygame.K_d]),
                float(keys[pygame.K_r]) - float(keys[pygame.K_f]),
                float(keys[pygame.K_t]) - float(keys[pygame.K_g]),
                float(keys[pygame.K_y]) - float(keys[pygame.K_h]),
                float(keys[pygame.K_u]) - float(keys[pygame.K_j]),
            ],
            dtype=np.float32,
        )
        return jnp.asarray(pose), jnp.asarray(0 if self._grip_open else 1)

    @override
    def close(self):
        self._renderer.close()
        super().close()
