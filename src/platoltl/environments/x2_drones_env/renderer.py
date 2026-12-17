"""A 3D renderer for the X2 drones environment, blitting MuJoCo frames into pygame.

MuJoCo renders offscreen and the frame is blitted, rather than MuJoCo owning the window, so the
environment keeps the shared render loop: teleop, reset, screenshots and the proposition and
reach-avoid debug overlay all come from `BaseRenderer`.

The target spheres and the world box are the task layer's geometry, not the MJCF's, so they are
drawn as scene decoration on top of the drones MuJoCo does know about.
"""

import os
from typing import override

import jax
import jax.numpy as jnp
import mujoco
import numpy as np

from platoltl.environments.predicates import Alphabet
from platoltl.environments.renderer.renderer import ContinuousTimeRenderer
from platoltl.environments.x2_drones_env.x2_drones_env import (
    EnvParams,
    EnvState,
    ObsFeatures,
    PrivilegedObsFeatures,
    ResetOptions,
    build_model,
)
from platoltl.utils.pygame_quiet import pygame

# Target spheres: red until some drone is inside, green while one is.
_SPHERE_UNSAT_RGBA = np.array([0.70, 0.24, 0.24, 0.18], dtype=np.float32)
_SPHERE_SAT_RGBA = np.array([0.24, 0.70, 0.35, 0.30], dtype=np.float32)
_BOX_RGBA = np.array([0.45, 0.45, 0.55, 1.0], dtype=np.float32)
# Half-width of the world-box wireframe, in metres. Thin enough to read as a line at the camera
# distance the box itself sets.
_BOX_EDGE_WIDTH = 0.03

# Digit keys select the teleop drone, so only this many drones are reachable from the keyboard.
_MAX_SELECTABLE_DRONES = 9

_ACTION_DIM = 4

# Camera distance that fits the whole world box, in multiples of its side length. The box is
# viewed corner-on, so the extent to cover is its diagonal, not its side.
_WORLD_FIT_DISTANCE = 1.7

_BOX_EDGES = (
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
)  # fmt: skip


def _add_geom(scene: mujoco.MjvScene, **kwargs) -> bool:
    """Append one decoration geom to an already-updated scene; False if the scene is full."""
    if scene.ngeom >= scene.maxgeom:
        return False
    mujoco.mjv_initGeom(scene.geoms[scene.ngeom], **kwargs)
    scene.ngeom += 1
    return True


def _draw_spheres(
    scene: mujoco.MjvScene, centres: np.ndarray, satisfied: np.ndarray, radius: float
) -> None:
    """Append one translucent sphere per `pos` target, labelled by instance. After `update_scene`.

    The label is the instance's index in `pred_inst_params`, so it names the proposition a formula
    refers to as `_pos_<i>_`.
    """
    for i, (centre, sat) in enumerate(zip(centres, satisfied, strict=True)):
        if not _add_geom(
            scene,
            type=mujoco.mjtGeom.mjGEOM_SPHERE,
            size=np.array([radius, 0.0, 0.0]),
            pos=np.asarray(centre, dtype=np.float64),
            mat=np.eye(3).flatten(),
            rgba=_SPHERE_SAT_RGBA if sat else _SPHERE_UNSAT_RGBA,
        ):
            return
        # `mjv_initGeom` clears the label, so it is set on the appended geom.
        scene.geoms[scene.ngeom - 1].label = f"P{i}"


def _draw_world_box(scene: mujoco.MjvScene, half_width: float) -> None:
    """Append the twelve edges of the world box as thin capsules.

    Leaving the box is a termination, so where it is has to be visible; MuJoCo draws no ground
    plane here because a flying task's world is the whole box, not a floor.
    """
    h = half_width
    corners = np.array(
        [
            [-h, -h, -h], [h, -h, -h], [h, h, -h], [-h, h, -h],
            [-h, -h, h], [h, -h, h], [h, h, h], [-h, h, h],
        ],
        dtype=np.float64,
    )  # fmt: skip
    for i, j in _BOX_EDGES:
        if not _add_geom(
            scene,
            type=mujoco.mjtGeom.mjGEOM_CAPSULE,
            size=np.zeros(3),
            pos=np.zeros(3),
            mat=np.eye(3).flatten(),
            rgba=_BOX_RGBA,
        ):
            return
        mujoco.mjv_connector(
            scene.geoms[scene.ngeom - 1],
            mujoco.mjtGeom.mjGEOM_CAPSULE,
            _BOX_EDGE_WIDTH,
            corners[i],
            corners[j],
        )


class Renderer(ContinuousTimeRenderer[ObsFeatures, ResetOptions]):
    def __init__(
        self,
        params: EnvParams,
        alphabet: Alphabet,
        screen_size: int = 800,
        camera_elevation: float = -20.0,
        camera_azimuth: float = 135.0,
        camera_distance: float | None = None,
    ):
        # SDL presents the window through an OpenGL context of its own, which MuJoCo's context
        # displaces when it renders, leaving the window blank. Software presentation is immune,
        # and SDL reads the hint when the window is created, so it is set before `super()`.
        os.environ.setdefault("SDL_FRAMEBUFFER_ACCELERATION", "0")
        super().__init__("X2 Drones Environment", alphabet, screen_size)

        self._params = params
        self._selected_drone = 0
        self._model = build_model(params.num_bodies)
        self._model.vis.global_.offwidth = max(
            self._model.vis.global_.offwidth, screen_size
        )
        self._model.vis.global_.offheight = max(
            self._model.vis.global_.offheight, screen_size
        )
        # The world holds no lights: the drone MJCF's is in its worldbody, which `attach_body`
        # leaves behind. The headlight is all there is, so it carries the whole exposure.
        self._model.vis.headlight.ambient[:] = 0.6
        self._model.vis.headlight.diffuse[:] = 1.0
        self._data = mujoco.MjData(self._model)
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
        # Fixed on the world box, which is centred on the origin and which nothing leaves alive.
        # A formula can ask two drones to hold different targets at once, so all of them have to
        # be in shot; a distance under `_WORLD_FIT_DISTANCE` crops the corners.
        self._camera.lookat[:] = np.zeros(3)
        self._camera.distance = (
            _WORLD_FIT_DISTANCE * params.world_size
            if camera_distance is None
            else camera_distance
        )
        self._camera.azimuth = camera_azimuth
        self._camera.elevation = camera_elevation

    @override
    def render_with_interpolation(
        self,
        state: EnvState,
        previous_state: EnvState,  # noqa: ARG002
        obs: ObsFeatures | None,  # noqa: ARG002
        alpha: float,  # noqa: ARG002
    ):
        """Render the current state.

        Ignores `alpha`: a drone's pose is a free joint per body, and interpolating it means
        slerping N quaternions for a step already short enough to read as continuous.
        """
        self._data.qpos[:] = np.asarray(state.data.qpos)
        mujoco.mj_forward(self._model, self._data)

        # The drawn sphere IS the labelling tolerance, so it reads the same domain the labeller
        # does rather than an `EnvParams` field that happens to hold the same number.
        domain = self._alphabet.spec("pos").args[0]
        centres = np.asarray(state.pred_inst_params.pos.pos_0)
        positions = np.asarray(state.positions)
        # An instance is satisfied by the nearest drone, matching the env's own label.
        distances = np.asarray(
            domain.distance(centres[None, :, :], positions[:, None, :])
        )
        satisfied = distances.min(axis=0) <= domain.tol

        self._renderer.update_scene(self._data, camera=self._camera)
        _draw_world_box(self._renderer.scene, self._params.world_size / 2.0)
        _draw_spheres(self._renderer.scene, centres, satisfied, domain.tol)
        # pygame indexes surfaces (x, y); a rendered frame is (row, column).
        frame = pygame.surfarray.make_surface(self._renderer.render().swapaxes(0, 1))
        self._screen.blit(frame, (0, 0))
        pygame.display.flip()

    @override
    def _format_obs(self, obs: ObsFeatures) -> str:
        lines = [f"Type: {type(obs).__name__}\n"]
        with jnp.printoptions(precision=2, suppress=True):
            for i, (pos, orient, vel, prox) in enumerate(
                zip(
                    obs.positions,
                    obs.orientations,
                    obs.velocities,
                    obs.proximity,
                    strict=True,
                )
            ):
                lines.append(f"  drone {i} position: {pos}\n")
                lines.append(f"  drone {i} orientation: {orient}\n")
                lines.append(f"  drone {i} velocity: {vel}\n")
                if prox.size:
                    lines.append(f"  drone {i} proximity (wall, drone): {prox}\n")
            if isinstance(obs, PrivilegedObsFeatures):
                # One packed vector, split back by the alphabet that packed it -- the exact inverse
                # of `_compute_obs`'s pack, not a second hand-written offset.
                params = self._alphabet.unflatten_params(obs.flat_norm_params)
                lines.append("  positions:\n")
                for i, row in enumerate(params.pos.pos_0):
                    lines.append(f"    [{i}]: {row}\n")
        return "".join(lines)

    @override
    def get_action(self, keys: pygame.key.ScancodeWrapper) -> jax.Array:
        """Heading-frame command for the selected drone: W/S=+-vx, E/D=+-vy, R/F=+-vz, T/G=+-yaw.

        Digit keys 1-9 select which drone the command drives; every other drone is commanded zero,
        which holds it hovering where it is. `vx`/`vy` are in the drone's own heading frame, so
        what a key does on screen depends on which way it is currently pointing.
        """
        selectable = min(self._params.num_bodies, _MAX_SELECTABLE_DRONES)
        for i in range(selectable):
            if keys[pygame.K_1 + i]:
                self._selected_drone = i

        vx = float(keys[pygame.K_w]) - float(keys[pygame.K_s])
        vy = float(keys[pygame.K_e]) - float(keys[pygame.K_d])
        vz = float(keys[pygame.K_r]) - float(keys[pygame.K_f])
        yaw_rate = float(keys[pygame.K_t]) - float(keys[pygame.K_g])

        action = np.zeros((self._params.num_bodies, _ACTION_DIM), dtype=np.float32)
        action[self._selected_drone] = (vx, vy, vz, yaw_rate)
        return jnp.asarray(action.reshape(-1))

    @override
    def close(self):
        self._renderer.close()
        super().close()
