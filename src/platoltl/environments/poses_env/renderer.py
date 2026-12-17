"""A 3D pygame renderer for the Poses environment.

Renders the position subspace in 3D under a perspective projection. Each body is drawn as an
orientation triad -- its body axes ``R(quat)`` projected from its position -- so applying an
angular-velocity action visibly rotates that body's frame. The rotation targets live in abstract
SO(3) rather than in the world, so they are drawn as reference triads at fixed anchor points above
the box, ringed by whether some body currently satisfies them (geodesic angle within the ``rot``
domain's tolerance).

The view is Z-up: the world's vertical axis is +Z, which is the robotics convention the arm
environments assume. A small RGB gnomon at a floor corner pins the world frame down visually, since
with free-rotating body triads on screen there is otherwise nothing to read orientation against.

Teleop drives one body at a time; the digit keys select which. The twist keys act on the selected
body and every other body holds still.
"""

from typing import override

import jax
import jax.numpy as jnp
import numpy as np

from platoltl.environments.poses_env.poses_env import (
    EnvParams,
    EnvState,
    ObsFeatures,
    PrivilegedObsFeatures,
    ResetOptions,
)
from platoltl.environments.predicates import Alphabet
from platoltl.environments.renderer.renderer import ContinuousTimeRenderer
from platoltl.utils.pygame_quiet import gfxdraw, pygame
from platoltl.utils.rotation import geodesic_angle, quat_to_matrix, rpy_to_quat

_FOV_DEG = 50.0
# Framed to fill the view while keeping the rotation-target anchor row (which sits above the box at
# z = h + 0.5) on-screen; look-at is the box center.
_CAM_DISTANCE = 4.2
_CAM_AZIMUTH_DEG = 45.0
_CAM_ELEVATION_DEG = 30.0
_CAM_LOOK_AT = np.array([0.0, 0.0, 0.0])

_BACKGROUND_COLOR = (30, 30, 35)
_BOX_COLOR = (100, 100, 120)
_GRID_COLOR = (60, 60, 70)
_BODY_COLOR = (59, 130, 246)
_SELECTED_BODY_COLOR = (250, 204, 21)
_POS_SPHERE_RED = (180, 60, 60, 120)
_POS_SPHERE_GREEN = (60, 180, 60, 160)
# Body-axis colours for orientation triads: x=red, y=green, z=blue. Shared by the body triads, the
# target triads and the world gnomon, so "red is x" means one thing everywhere on screen.
_AXIS_COLORS = ((231, 76, 60), (46, 204, 113), (52, 152, 219))
_ROT_SAT_COLOR = (60, 200, 90)
_ROT_UNSAT_COLOR = (120, 120, 130)
_BODY_AXIS_LEN = 0.5
_TARGET_AXIS_LEN = 0.22

# Digit keys select the teleop body, so only this many bodies are reachable from the keyboard.
_MAX_SELECTABLE_BODIES = 9

_TWIST_DIM = 6


class Renderer(ContinuousTimeRenderer[ObsFeatures, ResetOptions]):
    def __init__(self, params: EnvParams, alphabet: Alphabet, screen_size: int = 800):
        super().__init__("Poses Environment", alphabet, screen_size)
        self._params = params
        self._screen_size = screen_size
        self._cx = screen_size // 2
        self._cy = screen_size // 2
        self._selected_body = 0

        fov_rad = np.deg2rad(_FOV_DEG)
        self._focal = float((screen_size / 2) / np.tan(fov_rad / 2))

        self._setup_camera()

        self._sphere_surface = pygame.Surface(
            (screen_size, screen_size), pygame.SRCALPHA
        )
        self._label_font = pygame.font.SysFont(None, 20)
        self._info_font = pygame.font.SysFont(None, 18)
        self._frame_font = pygame.font.SysFont(None, 22)

        # Rotation targets live in abstract SO(3), so anchor their reference triads at fixed world
        # points in a row above the box. Purely a display layout -- the anchors carry no meaning.
        h = params.world_size / 2.0
        n = alphabet.count("rot")
        xs = np.linspace(-h * 0.85, h * 0.85, n)
        self._rot_anchors = np.stack(
            [xs, np.zeros(n), np.full(n, h + 0.5)], axis=1
        ).astype(np.float64)

    def _setup_camera(self):
        az = np.deg2rad(_CAM_AZIMUTH_DEG)
        el = np.deg2rad(_CAM_ELEVATION_DEG)
        d = _CAM_DISTANCE

        # Azimuth orbits about world Z; elevation lifts the camera along +Z.
        cam_pos = np.array(
            [d * np.cos(el) * np.sin(az), d * np.cos(el) * np.cos(az), d * np.sin(el)],
            dtype=np.float64,
        )
        self._cam_pos = cam_pos

        fwd = _CAM_LOOK_AT - cam_pos
        fwd /= np.linalg.norm(fwd)
        self._forward = fwd

        world_up = np.array([0.0, 0.0, 1.0])
        right = np.cross(world_up, fwd)
        self._right = right / np.linalg.norm(right)

        up = np.cross(fwd, self._right)
        self._up = up / np.linalg.norm(up)

    def _project(self, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        p_rel = pts - self._cam_pos
        x_cam = p_rel @ self._right
        y_cam = p_rel @ self._up
        z_cam = p_rel @ self._forward

        z_safe = np.maximum(z_cam, 0.01)
        x_s = (self._focal * x_cam / z_safe + self._cx).astype(int)
        y_s = (-self._focal * y_cam / z_safe + self._cy).astype(int)

        return np.stack([x_s, y_s], axis=1), z_cam

    def _draw_world_box(self):
        h = self._params.world_size / 2.0
        corners = np.array(
            [
                [-h, -h, -h],
                [h, -h, -h],
                [h, h, -h],
                [-h, h, -h],
                [-h, -h, h],
                [h, -h, h],
                [h, h, h],
                [-h, h, h],
            ],
            dtype=np.float64,
        )
        edges = [
            (0, 1),
            (1, 2),
            (2, 3),
            (3, 0),
            (4, 5),
            (5, 6),
            (6, 7),
            (7, 4),
            (0, 4),
            (1, 5),
            (2, 6),
            (3, 7),
        ]
        screen_pts, z_cams = self._project(corners)
        for i, j in edges:
            if z_cams[i] > 0 and z_cams[j] > 0:
                pygame.draw.line(
                    self._screen,
                    _BOX_COLOR,
                    screen_pts[i].tolist(),
                    screen_pts[j].tolist(),
                    1,
                )

    def _draw_grid_floor(self):
        # Floor is the z = -h plane (the world's bottom face), because the view is Z-up.
        h = self._params.world_size / 2.0
        z = -h
        coords = np.linspace(-h, h, 7)
        for x in coords:
            pts = np.array([[x, -h, z], [x, h, z]], dtype=np.float64)
            screen_pts, z_cams = self._project(pts)
            if z_cams[0] > 0 and z_cams[1] > 0:
                pygame.draw.line(
                    self._screen,
                    _GRID_COLOR,
                    screen_pts[0].tolist(),
                    screen_pts[1].tolist(),
                    1,
                )
        for y in coords:
            pts = np.array([[-h, y, z], [h, y, z]], dtype=np.float64)
            screen_pts, z_cams = self._project(pts)
            if z_cams[0] > 0 and z_cams[1] > 0:
                pygame.draw.line(
                    self._screen,
                    _GRID_COLOR,
                    screen_pts[0].tolist(),
                    screen_pts[1].tolist(),
                    1,
                )

    def _draw_world_frame(self):
        """Draw a small RGB world-axes gnomon (x red, y green, z blue) at a floor corner.

        A fixed reference for the world frame: with each body's triad free to rotate, there is
        otherwise nothing on screen that says which way +Z points.
        """
        h = self._params.world_size / 2.0
        origin = np.array([-h, -h, -h], dtype=np.float64)
        ends = origin[None, :] + np.eye(3) * (0.45 * h)  # rows: +X, +Y, +Z
        pts = np.concatenate([origin[None, :], ends], axis=0)  # (4, 3)
        screen_pts, z_cams = self._project(pts)
        if z_cams[0] <= 0:
            return
        ox, oy = int(screen_pts[0, 0]), int(screen_pts[0, 1])
        for k, label in enumerate(("x", "y", "z")):
            if z_cams[k + 1] <= 0:
                continue
            ex, ey = int(screen_pts[k + 1, 0]), int(screen_pts[k + 1, 1])
            pygame.draw.line(self._screen, _AXIS_COLORS[k], (ox, oy), (ex, ey), 2)
            self._screen.blit(
                self._frame_font.render(label, True, _AXIS_COLORS[k]), (ex, ey)
            )

    def _draw_pos_spheres(self, state: EnvState):
        positions = np.array(state.positions)
        centers = np.array(state.pred_inst_params.pos.pos_0)
        # The drawn sphere IS the labelling tolerance, so it reads the same domain the labeller
        # does rather than an `EnvParams` field that happens to hold the same number.
        domain = self._alphabet.spec("pos").args[0]
        screen_pts, z_cams = self._project(centers)
        proj_radii = np.maximum(
            (self._focal * domain.tol / np.maximum(z_cams, 0.01)).astype(int),
            4,
        )
        # An instance is satisfied by the nearest body, matching the env's own label.
        dists = np.asarray(domain.distance(centers[None, :, :], positions[:, None, :]))
        near = dists.min(axis=0) <= domain.tol
        order = np.argsort(-z_cams)

        self._sphere_surface.fill((0, 0, 0, 0))
        for i in order:
            if z_cams[i] <= 0:
                continue
            color = _POS_SPHERE_GREEN if near[i] else _POS_SPHERE_RED
            x, y, r = int(screen_pts[i, 0]), int(screen_pts[i, 1]), int(proj_radii[i])
            gfxdraw.filled_circle(self._sphere_surface, x, y, r, color)
            gfxdraw.aacircle(
                self._sphere_surface, x, y, r, (*color[:3], min(color[3] + 60, 255))
            )
        self._screen.blit(self._sphere_surface, (0, 0))

        for i in order:
            if z_cams[i] <= 0:
                continue
            x, y = int(screen_pts[i, 0]), int(screen_pts[i, 1])
            label = self._label_font.render(f"P{i}", True, (255, 255, 255))
            self._screen.blit(
                label, (x - label.get_width() // 2, y - label.get_height() // 2)
            )

    def _draw_triad(
        self,
        origin: np.ndarray,
        rot_matrix: np.ndarray,
        axis_len: float,
        width: int,
        satisfied: bool | None = None,
        origin_color: tuple[int, int, int] | None = None,
    ) -> tuple[int, int] | None:
        """Project and draw an orientation triad at ``origin`` with frame ``rot_matrix``.

        ``rot_matrix`` columns are the body axes expressed in the world frame, so each axis endpoint
        is ``origin + R[:, k] * axis_len``. Axes are depth-sorted (far drawn first). Returns the
        projected origin pixel, or ``None`` if the origin is behind the camera. When ``satisfied`` is
        given, draws a status ring (green satisfied / grey not).
        """
        ends = origin[None, :] + rot_matrix.T * axis_len  # (3, 3): rows = body axes
        pts = np.concatenate([origin[None, :], ends], axis=0)  # (4, 3)
        screen_pts, z_cams = self._project(pts)
        if z_cams[0] <= 0:
            return None
        ox, oy = int(screen_pts[0, 0]), int(screen_pts[0, 1])
        for k in np.argsort(-z_cams[1:]):  # far axes first
            if z_cams[k + 1] <= 0:
                continue
            pygame.draw.line(
                self._screen,
                _AXIS_COLORS[k],
                (ox, oy),
                (int(screen_pts[k + 1, 0]), int(screen_pts[k + 1, 1])),
                width,
            )
        if origin_color is not None:
            gfxdraw.filled_circle(self._screen, ox, oy, 3, (*origin_color, 255))
            gfxdraw.aacircle(self._screen, ox, oy, 3, (*origin_color, 255))
        if satisfied is not None:
            ring = _ROT_SAT_COLOR if satisfied else _ROT_UNSAT_COLOR
            gfxdraw.aacircle(self._screen, ox, oy, 6, (*ring, 255))
        return ox, oy

    def _draw_body_triads(self, positions: np.ndarray, rot_matrices: np.ndarray):
        """Draw one triad per body, the teleop-selected one highlighted.

        Bodies are labelled only when there is more than one; a single-body world has nothing to
        tell apart and the label would just sit on top of the triad.
        """
        multiple = positions.shape[0] > 1
        for i in range(positions.shape[0]):
            selected = multiple and i == self._selected_body
            origin = self._draw_triad(
                positions[i],
                rot_matrices[i],
                _BODY_AXIS_LEN,
                3,
                origin_color=_SELECTED_BODY_COLOR if selected else _BODY_COLOR,
            )
            if origin is not None and multiple:
                label = self._label_font.render(
                    f"B{i}", True, _SELECTED_BODY_COLOR if selected else (220, 220, 220)
                )
                self._screen.blit(
                    label, (origin[0] - label.get_width() // 2, origin[1] + 8)
                )

    def _draw_rot_targets(self, state: EnvState) -> tuple[np.ndarray, np.ndarray]:
        """Draw each rotation target as a reference triad at its fixed anchor.

        Returns ``(geodesic_angles, satisfied)`` for the text readout, the angle being to the
        nearest body as the env's own label is. The targets are stored as RPY, so the quaternions
        are recomputed here rather than cached on the state -- a cache re-derived every frame is a
        second copy that can disagree and buys nothing.
        """
        domain = self._alphabet.spec("rot").args[0]
        target_quats = rpy_to_quat(state.pred_inst_params.rot.rot_0)
        geo = np.asarray(
            geodesic_angle(state.quats[:, None, :], target_quats[None, :, :])
        ).min(axis=0)
        sat = geo <= domain.tol
        target_mats = np.asarray(quat_to_matrix(target_quats))  # (n, 3, 3)
        for i in range(self._rot_anchors.shape[0]):
            origin = self._draw_triad(
                self._rot_anchors[i],
                target_mats[i],
                _TARGET_AXIS_LEN,
                2,
                satisfied=bool(sat[i]),
            )
            if origin is not None:
                label = self._label_font.render(f"R{i}", True, (210, 210, 210))
                self._screen.blit(
                    label, (origin[0] - label.get_width() // 2, origin[1] - 18)
                )
        return geo, sat

    def _draw_rotation_readout(self, geo: np.ndarray, sat: np.ndarray):
        """Text overlay of per-target geodesic angle (degrees) and active flag."""
        x0, y0 = 10, 10
        lines = ["rot targets (geodesic, nearest body):"]
        for i, (ang, active) in enumerate(zip(np.degrees(geo), sat, strict=True)):
            lines.append(f"  R{i}: {ang:5.1f} deg" + ("  ACTIVE" if active else ""))
        if self._params.num_bodies > 1:
            lines.append(f"teleop body: B{self._selected_body}  (1-9 to select)")
        for j, line in enumerate(lines):
            surf = self._info_font.render(line, True, (200, 200, 200))
            self._screen.blit(surf, (x0, y0 + j * 16))

    @override
    def render_with_interpolation(
        self,
        state: EnvState,
        previous_state: EnvState,
        obs: ObsFeatures | None,
        alpha: float,
    ):
        positions = (1.0 - alpha) * np.array(
            previous_state.positions
        ) + alpha * np.array(state.positions)
        # nlerp each body's orientation (sign-aligned to take the short way around).
        q0 = np.array(previous_state.quats, dtype=np.float64)
        q1 = np.array(state.quats, dtype=np.float64)
        q1 = np.where(np.sum(q0 * q1, axis=-1, keepdims=True) < 0.0, -q1, q1)
        q = (1.0 - alpha) * q0 + alpha * q1
        norms = np.linalg.norm(q, axis=-1, keepdims=True)
        q = np.where(norms > 0.0, q / np.where(norms > 0.0, norms, 1.0), q1)
        rot_matrices = np.asarray(quat_to_matrix(jnp.asarray(q)))

        self._screen.fill(_BACKGROUND_COLOR)
        self._draw_world_box()
        self._draw_grid_floor()
        self._draw_world_frame()
        self._draw_pos_spheres(state)
        self._draw_body_triads(positions, rot_matrices)
        geo, sat = self._draw_rot_targets(state)
        self._draw_rotation_readout(geo, sat)
        pygame.display.flip()

    @override
    def _format_obs(self, obs: ObsFeatures) -> str:
        lines = [f"Type: {type(obs).__name__}\n"]
        with jnp.printoptions(precision=2, suppress=True):
            for i, (pos, orient) in enumerate(
                zip(obs.positions, obs.orientations, strict=True)
            ):
                lines.append(f"  body {i} position: {pos}\n")
                lines.append(f"  body {i} orientation: {orient}\n")
            if isinstance(obs, PrivilegedObsFeatures):
                # One packed vector, split back by the alphabet that packed it -- the exact inverse
                # of `_compute_obs`'s pack, not a second hand-written offset.
                params = self._alphabet.unflatten_params(obs.flat_norm_params)
                for name, block in (
                    ("positions", params.pos.pos_0),
                    ("rotations", params.rot.rot_0),
                ):
                    lines.append(f"  {name}:\n")
                    for i, row in enumerate(block):
                        lines.append(f"    [{i}]: {row}\n")
        return "".join(lines)

    @override
    def get_action(self, keys: pygame.key.ScancodeWrapper) -> jax.Array:
        """Body-frame twist for the selected body. Linear: W/S=+-vX, E/D=+-vY, R/F=+-vZ.

        Angular: T/G=+-wX, Y/H=+-wY, U/J=+-wZ. Digit keys 1-9 select which body the twist drives;
        every other body is commanded zero. All six components are in the selected body's own
        frame, so what a key does on screen depends on that body's current orientation -- which is
        why bodies are drawn as triads rather than dots.
        """
        selectable = min(self._params.num_bodies, _MAX_SELECTABLE_BODIES)
        for i in range(selectable):
            if keys[pygame.K_1 + i]:
                self._selected_body = i

        vx = float(keys[pygame.K_w]) - float(keys[pygame.K_s])
        vy = float(keys[pygame.K_e]) - float(keys[pygame.K_d])
        vz = float(keys[pygame.K_r]) - float(keys[pygame.K_f])
        wx = float(keys[pygame.K_t]) - float(keys[pygame.K_g])
        wy = float(keys[pygame.K_y]) - float(keys[pygame.K_h])
        wz = float(keys[pygame.K_u]) - float(keys[pygame.K_j])

        action = np.zeros((self._params.num_bodies, _TWIST_DIM), dtype=np.float32)
        action[self._selected_body] = (vx, vy, vz, wx, wy, wz)
        return jnp.asarray(action.reshape(-1))
