"""A 3D renderer for the Go1 RGB zone environment, blitting MuJoCo frames into pygame.

MuJoCo renders offscreen and the frame is blitted, rather than MuJoCo owning the window, so
the environment keeps the shared render loop: teleop, reset, screenshots and the proposition
and reach-avoid debug overlay all come from `BaseRenderer`.

The camera is fixed on the whole arena, so where the robot is going is visible along with where
it is. `at(rgb)` names a colour rather than a place, so each instance is drawn as a swatch in
that colour, in a row above the arena, against a halo that is red while the instance is
unsatisfied and green while it holds.
"""

import os
from typing import override

import jax
import jax.numpy as jnp
import mujoco
import numpy as np

from platoltl.environments.assets import GO1_SCENE, asset_path
from platoltl.environments.go1_rgb_zone_env.go1_rgb_zone_env import (
    EnvParams,
    EnvState,
    Go1RGBZoneEnv,
)
from platoltl.environments.renderer.renderer import (
    ContinuousTimeRenderer,
    camera_position,
    satisfied_instances,
    view_setbacks,
)
from platoltl.environments.rgb_zone_env.rgb_zone_env import ObsFeatures, ResetOptions
from platoltl.utils.pygame_quiet import pygame

# Height of the zone discs above the floor, in metres. Large enough to win the depth test
# against the floor plane, small enough that a foot never visibly intersects one.
_ZONE_HEIGHT = 0.002

# Camera distance that fits the whole arena, in multiples of its side. The square is viewed
# corner-on, so the extent to cover is its diagonal, not its side; the steeper the elevation, the
# less that diagonal foreshortens and the closer the camera can sit.
_WORLD_FIT_DISTANCE = 1.35

# The swatch row, in fractions of the arena side: how far past the centre it hangs, how high it
# floats, the spacing along it, and the radii of a swatch and of its halo.
_ROW_REACH = 0.45
_ROW_HEIGHT = 0.22
_ROW_PITCH = 0.12
_SWATCH_RADIUS = 0.035
# A swatch carries its truth as an opaque halo set back behind it, since a translucent shell over
# a swatch tints the very colour that swatch exists to name. Radius under half the row pitch, so
# the halos of neighbouring instances never merge.
_HALO_RADIUS = 0.052
_HALO_SETBACK = 0.045

# Swatch halos: red until the robot stands in a zone of that colour, green while it does.
_HALO_UNSAT_RGBA = np.array([0.72, 0.26, 0.26, 1.0], dtype=np.float32)
_HALO_SAT_RGBA = np.array([0.24, 0.70, 0.35, 1.0], dtype=np.float32)


def _draw_zones(
    scene: mujoco.MjvScene, centers: np.ndarray, rgbs: np.ndarray, radius: float
) -> None:
    """Append one flat disc per zone to an already-updated scene.

    The zones are the task layer's geometry, not the MJCF's, so they exist only as scene
    decoration. Call after `update_scene`, which resets the geom count.
    """
    for centre, rgb in zip(centers, rgbs, strict=True):
        if scene.ngeom >= scene.maxgeom:
            return
        mujoco.mjv_initGeom(
            scene.geoms[scene.ngeom],
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            size=np.array([radius, _ZONE_HEIGHT, 0.0]),
            pos=np.array([centre[0], centre[1], _ZONE_HEIGHT]),
            mat=np.eye(3).flatten(),
            rgba=np.array([*rgb, 0.55], dtype=np.float32),
        )
        scene.ngeom += 1


def _add_geom(scene: mujoco.MjvScene, **kwargs) -> bool:
    """Append one decoration geom to an already-updated scene; False if the scene is full."""
    if scene.ngeom >= scene.maxgeom:
        return False
    mujoco.mjv_initGeom(scene.geoms[scene.ngeom], **kwargs)
    scene.ngeom += 1
    return True


def _row_origins(count: int, camera: mujoco.MjvCamera, world_size: float) -> np.ndarray:
    """`count` evenly spaced points in a screen-horizontal row above the far side of the arena.

    Laid out along the camera's own right vector rather than a world axis, so the row still
    reads as a row from whichever azimuth the scene is viewed.
    """
    azimuth = np.deg2rad(camera.azimuth)
    forward = np.array([np.cos(azimuth), np.sin(azimuth), 0.0])
    right = np.cross(forward, [0.0, 0.0, 1.0])
    centre = (
        np.asarray(camera.lookat, dtype=np.float64)
        + forward * (_ROW_REACH * world_size)
        + np.array([0.0, 0.0, _ROW_HEIGHT * world_size])
    )
    offsets = (np.arange(count) - (count - 1) / 2) * (_ROW_PITCH * world_size)
    return centre + offsets[:, None] * right


def _draw_swatches(
    scene: mujoco.MjvScene,
    colours: np.ndarray,
    satisfied: np.ndarray,
    origins: np.ndarray,
    halo_origins: np.ndarray,
    world_size: float,
) -> None:
    """One opaque sphere per `at` target in the colour it names, against its truth halo.

    `halo_origins` are the swatch positions set back away from the camera, so a swatch draws over
    its halo and only a ring of the halo shows.
    """
    for i, (rgb, sat, origin, halo) in enumerate(
        zip(colours, satisfied, origins, halo_origins, strict=True)
    ):
        if not _add_geom(
            scene,
            type=mujoco.mjtGeom.mjGEOM_SPHERE,
            size=np.array([_HALO_RADIUS * world_size, 0.0, 0.0]),
            pos=halo,
            mat=np.eye(3).flatten(),
            rgba=_HALO_SAT_RGBA if sat else _HALO_UNSAT_RGBA,
        ):
            return
        # `mjv_initGeom` clears the label, so it is set on the appended geom.
        scene.geoms[scene.ngeom - 1].label = f"Z{i}"
        if not _add_geom(
            scene,
            type=mujoco.mjtGeom.mjGEOM_SPHERE,
            size=np.array([_SWATCH_RADIUS * world_size, 0.0, 0.0]),
            pos=origin,
            mat=np.eye(3).flatten(),
            rgba=np.concatenate([np.asarray(rgb, dtype=np.float32), [1.0]]),
        ):
            return


def _fix_lights(model: mujoco.MjModel) -> None:
    """Make every light a fixed directional one, aimed from where it sits at the origin.

    The MJCF aims a spotlight at the trunk, so its pool of light travels the arena with the robot.
    A directional light lights the arena the same wherever the robot stands.
    """
    positions = np.asarray(model.light_pos, dtype=np.float64)
    model.light_mode[:] = mujoco.mjtCamLight.mjCAMLIGHT_FIXED
    model.light_dir[:] = -positions / np.linalg.norm(positions, axis=-1, keepdims=True)


def _make_camera(distance: float, azimuth: float, elevation: float) -> mujoco.MjvCamera:
    """A free camera fixed on the arena, which is centred on the origin."""
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = np.zeros(3)
    camera.distance = distance
    camera.azimuth = azimuth
    camera.elevation = elevation
    return camera


class Renderer(ContinuousTimeRenderer[ObsFeatures, ResetOptions]):
    def __init__(
        self,
        env: Go1RGBZoneEnv,
        params: EnvParams,
        screen_size: int = 800,
        camera_distance: float | None = None,
        camera_azimuth: float = 120.0,
        camera_elevation: float = -50.0,
    ):
        # SDL presents the window through an OpenGL context of its own, which MuJoCo's context
        # displaces when it renders, leaving the window blank. Software presentation is immune,
        # and SDL reads the hint when the window is created, so it is set before `super()`.
        os.environ.setdefault("SDL_FRAMEBUFFER_ACCELERATION", "0")
        super().__init__("Go1 RGB Zone Environment", env.alphabet, screen_size)

        # Held so a target's truth comes from the labeller rather than a second derivation here.
        self._env = env
        self._params = params
        self._model = mujoco.MjModel.from_xml_path(str(asset_path(GO1_SCENE)))
        _fix_lights(self._model)
        # The MJCF sizes the offscreen framebuffer for its own defaults; a larger window than
        # that is refused rather than scaled.
        self._model.vis.global_.offwidth = max(
            self._model.vis.global_.offwidth, screen_size
        )
        self._model.vis.global_.offheight = max(
            self._model.vis.global_.offheight, screen_size
        )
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
        distance = (
            _WORLD_FIT_DISTANCE * params.world_size
            if camera_distance is None
            else camera_distance
        )
        self._camera = _make_camera(distance, camera_azimuth, camera_elevation)
        # The row and its halos are fixed in the world, so they are laid out once.
        self._row_origins = _row_origins(
            env.alphabet.count("at"), self._camera, params.world_size
        )
        self._halo_origins = self._row_origins + view_setbacks(
            self._row_origins,
            camera_position(
                self._camera.lookat, distance, camera_azimuth, camera_elevation
            ),
            _HALO_SETBACK * params.world_size,
        )

    @override
    def get_action(self, keys: pygame.key.ScancodeWrapper) -> jax.Array:
        """Gets an action from user input."""
        speed = 0.0
        angular_velocity = 0.0

        if keys[pygame.K_w]:
            speed = 1.0
        if keys[pygame.K_s]:
            speed = -1.0
        if keys[pygame.K_a]:
            angular_velocity = 1.0
        if keys[pygame.K_d]:
            angular_velocity = -1.0

        return jnp.array([speed, angular_velocity])

    @override
    def render_with_interpolation(
        self,
        state: EnvState,
        previous_state: EnvState,  # noqa: ARG002
        obs: ObsFeatures | None,  # noqa: ARG002
        alpha: float,  # noqa: ARG002
    ):
        """Render the current state.

        Ignores `alpha`: interpolating a pose means slerping the torso quaternion and lerping
        twelve joints, which buys little at a 50 Hz control step.
        """
        qpos = np.asarray(state.data.qpos)
        self._data.qpos[:] = qpos
        mujoco.mj_forward(self._model, self._data)

        self._renderer.update_scene(self._data, camera=self._camera)
        _draw_zones(
            self._renderer.scene,
            np.asarray(state.zone_centers),
            np.asarray(state.zone_rgbs),
            self._params.zone_radius,
        )
        _draw_swatches(
            self._renderer.scene,
            np.asarray(state.pred_inst_params.at.rgb_0),
            satisfied_instances(self._env, state, self._params, "at"),
            self._row_origins,
            self._halo_origins,
            self._params.world_size,
        )
        # pygame indexes surfaces (x, y); a rendered frame is (row, column).
        frame = pygame.surfarray.make_surface(self._renderer.render().swapaxes(0, 1))
        self._screen.blit(frame, (0, 0))
        pygame.display.flip()

    @override
    def close(self):
        self._renderer.close()
        super().close()
