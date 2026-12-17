"""A 2D Pygame renderer for RGBXYWarehouseEnv."""

from typing import override

import jax
import jax.numpy as jnp

from platoltl.environments.predicates import Alphabet
from platoltl.environments.renderer.renderer import ContinuousTimeRenderer
from platoltl.environments.rgb_xy_warehouse_env.rgb_xy_warehouse_env import (
    _DO_NOTHING_INDEX,
    _DROP_0_INDEX,
    _DROP_1_INDEX,
    _PICKUP_0_INDEX,
    _PICKUP_1_INDEX,
    EnvParams,
    EnvState,
    ObsFeatures,
    PrivilegedRGBLidarObsFeatures,
    ResetOptions,
    RGBLidarGraspObsFeatures,
    RGBLidarObsFeatures,
)
from platoltl.utils.pygame_quiet import gfxdraw, pygame

# Column 4 of an rgb_lidar row is a 0/1 detection flag; compare against the midpoint so a
# float-valued flag still reads as set.
_LIDAR_DETECTED = 0.5


class Renderer(ContinuousTimeRenderer[ObsFeatures, ResetOptions]):
    def __init__(
        self,
        params: EnvParams,
        alphabet: Alphabet,
        screen_size: int = 800,
        show_lidar: bool = False,
    ):
        super().__init__("RGBXYWarehouse Environment", alphabet, screen_size)

        self._params = params
        # How many instances of each predicate a task may name is the alphabet's, not the
        # environment params'. `num_circles` used to live on the params and is gone.
        self._alphabet = alphabet
        self._screen_size = screen_size
        self.draw_lidar = show_lidar

        self._background = pygame.Surface(self._screen.get_size())

        # World coordinates are in [-world_size/2, world_size/2].
        # Screen coordinates: (0, 0) top-left, (screen_size, screen_size) bottom-right.
        self._world_to_screen_scale = screen_size / params.world_size
        self._world_offset = (
            params.world_size / 2.0
        )  # shift so world center = screen center

        self._agent_radius_px = max(int(0.1 * self._world_to_screen_scale), 4)
        self._object_radius_px = max(
            int(params.pickup_radius * self._world_to_screen_scale), 4
        )
        self._circle_radius_px = max(
            int(params.circle_radius * self._world_to_screen_scale), 4
        )

        self._agent_color = (59, 130, 246)  # blue-500
        self._agent_heading_color = (59, 130, 246, 180)
        self._circle_label_color = (80, 80, 80)

        # Sized off the circle so the index stays inside it at any world scale.
        self._label_font = pygame.font.SysFont(
            None, max(int(1.4 * self._circle_radius_px), 20)
        )

        self._render_background()

    def _render_background(self):
        grid_size = 50
        grid_color_1 = (248, 250, 252)
        grid_color_2 = (241, 245, 249)
        self._background.fill(grid_color_1)
        for y in range(0, self._screen_size, grid_size):
            for x in range(0, self._screen_size, grid_size):
                if (y // grid_size + x // grid_size) % 2 == 1:
                    rect = pygame.Rect(x, y, grid_size, grid_size)
                    self._background.fill(grid_color_2, rect)

    def _world_to_screen_single(self, pos: jax.Array) -> tuple[int, int]:
        """Convert world (x, y) in [-world_size/2, world_size/2] to screen pixels."""
        sx = int((float(pos[0]) + self._world_offset) * self._world_to_screen_scale)
        sy = int(
            self._screen_size
            - (float(pos[1]) + self._world_offset) * self._world_to_screen_scale
        )
        return sx, sy

    def _draw_circle(self, surface, color, position, radius):
        gfxdraw.aacircle(surface, int(position[0]), int(position[1]), radius, color)
        gfxdraw.filled_circle(
            surface, int(position[0]), int(position[1]), radius, color
        )

    def _rgb_to_pygame(
        self, rgb: jax.Array, alpha: int = 220
    ) -> tuple[int, int, int, int]:
        """Convert normalized [0, 1] RGB to pygame (R, G, B, A)."""
        r = int(float(jnp.clip(rgb[0], 0.0, 1.0)) * 255)
        g = int(float(jnp.clip(rgb[1], 0.0, 1.0)) * 255)
        b = int(float(jnp.clip(rgb[2], 0.0, 1.0)) * 255)
        return (r, g, b, alpha)

    def _render_circles(self, state: EnvState):
        """Draw circle targets as outlined circles with their predicate index."""
        for i, center in enumerate(state.pred_inst_params.xy.pos_0):
            pos = self._world_to_screen_single(center)
            # White fill with gray outline
            self._draw_circle(
                self._screen, (200, 200, 200, 80), pos, self._circle_radius_px
            )
            gfxdraw.aacircle(
                self._screen,
                pos[0],
                pos[1],
                self._circle_radius_px,
                (120, 120, 120, 200),
            )
            label = self._label_font.render(str(i), True, self._circle_label_color)
            self._screen.blit(label, label.get_rect(center=pos))

    def _render_objects(self, state: EnvState):
        """Draw available objects as colored circles."""
        for i in range(self._params.num_colors * self._params.objects_per_color):
            if state.object_available[i]:
                rgb = state.object_rgbs[i]
                color = self._rgb_to_pygame(rgb)
                pos = self._world_to_screen_single(state.object_positions[i])
                self._draw_circle(self._screen, color, pos, self._object_radius_px)

    def _draw_agent(self, position: jax.Array, angle: jax.Array, state: EnvState):
        """Draw agent body, heading indicator, and carried object indicator."""
        pos = self._world_to_screen_single(position)
        self._draw_circle(self._screen, self._agent_color, pos, self._agent_radius_px)

        # Heading indicator
        cos_a = float(jnp.cos(angle))
        sin_a = float(jnp.sin(angle))
        rect_w = 0.02
        rect_l = 0.2
        corners_local = jnp.array(
            [
                [0.0, -rect_w / 2],
                [rect_l, -rect_w / 2],
                [rect_l, rect_w / 2],
                [0.0, rect_w / 2],
            ]
        )
        rotation = jnp.array([[cos_a, -sin_a], [sin_a, cos_a]])
        corners_world = jnp.dot(corners_local, rotation.T) + position
        screen_corners = [
            self._world_to_screen_single(corners_world[k]) for k in range(4)
        ]
        gfxdraw.filled_polygon(self._screen, screen_corners, self._agent_heading_color)
        gfxdraw.aapolygon(self._screen, screen_corners, self._agent_heading_color)

        # Show carried objects as small colored circles (offset for each slot)
        small_r = max(self._agent_radius_px // 2 - 2, 2)
        offsets = [(-small_r, 0), (small_r, 0)]
        for slot, offset in enumerate(offsets):
            idx = int(state.carrying_obj_idxs[slot])
            if idx != -1:
                rgb = state.object_rgbs[idx]
                carry_color = self._rgb_to_pygame(rgb)
                slot_pos = (pos[0] + offset[0], pos[1] + offset[1])
                self._draw_circle(self._screen, carry_color, slot_pos, small_r)

    @override
    def render_with_interpolation(
        self,
        state: EnvState,
        previous_state: EnvState,
        obs: ObsFeatures | None,
        alpha: float,
    ):
        self._screen.blit(self._background, (0, 0))

        self._render_circles(state)
        self._render_objects(state)

        # Interpolate agent position and angle for smooth rendering
        interpolated_position = (
            previous_state.position * (1.0 - alpha) + state.position * alpha
        )
        angle_diff = (state.angle - previous_state.angle + jnp.pi) % (
            2 * jnp.pi
        ) - jnp.pi
        interpolated_angle = previous_state.angle + alpha * angle_diff

        self._draw_agent(interpolated_position, interpolated_angle, state)

        pygame.display.flip()

    @override
    def _format_obs(self, obs: ObsFeatures) -> str:
        if not isinstance(
            obs,
            RGBLidarObsFeatures
            | RGBLidarGraspObsFeatures
            | PrivilegedRGBLidarObsFeatures,
        ):
            return f"{obs}\n"

        lines = [f"Type: {type(obs).__name__}\n"]
        with jnp.printoptions(precision=2, suppress=True):
            for field, value in obs._asdict().items():
                if not isinstance(value, jax.Array):
                    lines.append(f"  {field}: {value}\n")
                    continue
                if field == "carrying_rgb":
                    lines.append(f"  {field}:\n")
                    for slot, row in enumerate(value):
                        lines.append(
                            f"    slot {slot}: [{row[0]:5.2f}, {row[1]:5.2f}, {row[2]:5.2f}]\n"
                        )
                elif field == "rgb_lidar":
                    lines.append(f"  {field}: shape {value.shape}\n")
                    lines.append(self._format_rgb_lidar_field(value))
                elif field == "flat_norm_params":
                    lines.append(f"  {field}: shape {value.shape}\n")
                    lines.append(self._format_flat_norm_params(value))
                else:
                    lines.append(f"  {field}: {value}\n")
        return "".join(lines)

    def _format_rgb_lidar_field(self, value: jax.Array) -> str:
        """Format rgb_lidar (num_bins, 5) as a table."""
        lines = []
        detected = int(jnp.sum(value[:, 4] > _LIDAR_DETECTED))
        lines.append(f"    Detected bins: {detected}/{value.shape[0]}\n")
        lines.append(
            f"      {'Bin':>3} | {'R':>5} | {'G':>5} | {'B':>5} | {'Int':>5} | {'Det':>3}\n"
        )
        lines.append(
            f"      {'-' * 3}-+-{'-' * 5}-+-{'-' * 5}-+-{'-' * 5}-+-{'-' * 5}-+-{'-' * 3}\n"
        )
        for i, row in enumerate(value):
            if row[4] > _LIDAR_DETECTED:
                lines.append(
                    f"      {i:3d} | {row[0]:5.2f} | {row[1]:5.2f} | {row[2]:5.2f} | {row[3]:5.2f} | {int(row[4]):3d}\n"
                )
        return "".join(lines)

    def _format_flat_norm_params(self, value: jax.Array) -> str:
        """Format flat flat_norm_params as RGB colors and XY positions."""
        lines = []
        nc = self._alphabet.count("has")
        ncir = self._alphabet.count("xy")
        rgb_part = value[: nc * 3].reshape(nc, 3)
        xy_part = value[nc * 3 :].reshape(ncir, 2)
        lines.append(f"    has params ({nc} colors, normalized to [-1,1]):\n")
        for i, row in enumerate(rgb_part):
            lines.append(
                f"      [{i}] r={row[0]:5.2f} g={row[1]:5.2f} b={row[2]:5.2f}\n"
            )
        lines.append(f"    xy params ({ncir} circles, normalized by world_size/2):\n")
        for j, row in enumerate(xy_part):
            lines.append(f"      [{j}] x={row[0]:5.2f} y={row[1]:5.2f}\n")
        return "".join(lines)

    @override
    def get_action(
        self, keys: pygame.key.ScancodeWrapper
    ) -> tuple[jax.Array, jax.Array]:
        """Map keyboard input to (continuous, discrete) action pair.

        W/S: forward/backward force
        A/D: rotate left/right
        E: pickup slot 0,  Shift+E: drop slot 0
        R: pickup slot 1,  Shift+R: drop slot 1
        """
        force = 0.0
        angular = 0.0
        discrete = _DO_NOTHING_INDEX

        if keys[pygame.K_w]:
            force = 1.0
        elif keys[pygame.K_s]:
            force = -1.0
        if keys[pygame.K_a]:
            angular = 1.0
        elif keys[pygame.K_d]:
            angular = -1.0

        shift = keys[pygame.K_LSHIFT] or keys[pygame.K_RSHIFT]
        if keys[pygame.K_e] and shift:
            discrete = _DROP_0_INDEX
        elif keys[pygame.K_e]:
            discrete = _PICKUP_0_INDEX
        elif keys[pygame.K_r] and shift:
            discrete = _DROP_1_INDEX
        elif keys[pygame.K_r]:
            discrete = _PICKUP_1_INDEX

        return (
            jnp.array([force, angular], dtype=jnp.float32),
            jnp.array(discrete, dtype=jnp.int32),
        )
