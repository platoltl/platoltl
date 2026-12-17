from typing import override

import jax
import jax.numpy as jnp
import numpy as np

from platoltl.environments.fallout_world.fallout_world import (
    EnvState,
    FalloutWorld,
    ObsFeatures,
    ResetOptions,
)
from platoltl.environments.predicates import Alphabet
from platoltl.environments.renderer.renderer import DiscreteTimeRenderer
from platoltl.utils.pygame_quiet import pygame


class FalloutWorldRenderer(DiscreteTimeRenderer[ObsFeatures, ResetOptions]):
    """Renderer for the FalloutWorld environment."""

    def __init__(
        self,
        title: str,
        alphabet: Alphabet,
        screen_size: int = 800,
        grid_size: int = 9,
    ):
        super().__init__(title, alphabet, screen_size)
        self.grid_size = grid_size
        self.cell_size = screen_size // self.grid_size

        # Snap to a whole number of cells, updating the inherited `screen_size`: video encoding
        # sizes its frames from that attribute, so it must match the actual surface.
        self.screen_size = self.grid_size * self.cell_size
        if self._screen.get_size() != (self.screen_size, self.screen_size):
            self._screen = pygame.display.set_mode((self.screen_size, self.screen_size))

        # Colors
        self.bg_color = (240, 240, 240)
        self.radiation_color = (255, 0, 0)
        self.agent_color = (59, 130, 246)
        self.border_color = (100, 100, 100)
        self.text_color_normal = (0, 0, 0)
        self.text_color_agent = (255, 255, 255)

        self.font = pygame.font.Font(None, int(self.cell_size * 1.3))
        self._canvas = pygame.Surface((self.screen_size, self.screen_size))
        self._radiation_surface = pygame.Surface(
            (self.cell_size, self.cell_size), pygame.SRCALPHA
        )
        self._hazard_surface = pygame.Surface(
            (self.cell_size, self.cell_size), pygame.SRCALPHA
        )
        self._create_hatching_texture()

    def _create_hatching_texture(self):
        """Creates a hatched texture for hazardous areas."""
        hatch_color = (50, 50, 50, 160)  # Dark semi-transparent
        width = self.cell_size
        height = self.cell_size
        spacing = 8

        for x in range(-height, width, spacing):
            # Draw diagonal lines /
            start_pos = (x, height)
            end_pos = (x + height, 0)
            pygame.draw.line(self._hazard_surface, hatch_color, start_pos, end_pos, 2)

    @override
    def render(
        self,
        state: EnvState,
        _,
    ):
        """Renders the environment state."""
        radiation_grid = np.array(state.radiation)
        agent_pos = np.array(state.position)

        # Read predicate-keyed, and take the cells through the environment's own converter: the
        # continuous `loc` parameter becomes a cell in exactly one place, so the picture cannot
        # round differently from the labeller.
        loc_coords = np.array(FalloutWorld._cells(state.pred_inst_params))
        thresholds = np.asarray(state.pred_inst_params.rad.thr_0).reshape(-1)
        # The lowest threshold is the most permissive hazard boundary; an alphabet with no `rad`
        # predicate at all has no hazard to hatch.
        rad_threshold = float(thresholds.min()) if thresholds.size else np.inf

        self._canvas.fill(self.bg_color)

        for r in range(self.grid_size):
            for c in range(self.grid_size):
                rect = pygame.Rect(
                    c * self.cell_size,
                    r * self.cell_size,
                    self.cell_size,
                    self.cell_size,
                )

                # Draw radiation overlay
                radiation_level = radiation_grid[r, c, 0]
                alpha = int(radiation_level * 255)
                self._radiation_surface.fill((*self.radiation_color, alpha))
                self._canvas.blit(self._radiation_surface, rect.topleft)

                # Draw hazard hatching if radiation reaches the threshold (`>=`, as `rad(t)` is
                # defined and as `compute_propositions` evaluates it)
                if radiation_level >= rad_threshold:
                    self._canvas.blit(self._hazard_surface, rect.topleft)

                # Draw border
                pygame.draw.rect(self._canvas, self.border_color, rect, 1)

        # Draw locations and agent
        is_agent_on_loc = -1
        for i, loc in enumerate(loc_coords):
            if np.array_equal(agent_pos, loc):
                is_agent_on_loc = i
            self._draw_text_in_cell(
                str(i),
                (loc[0], loc[1]),
                self.text_color_normal,
            )

        self._draw_agent(agent_pos, is_agent_on_loc, loc_coords)

        self._screen.blit(self._canvas, (0, 0))
        pygame.display.flip()

    def _draw_agent(self, agent_pos, on_loc_idx, loc_coords):
        agent_rect = pygame.Rect(
            agent_pos[1] * self.cell_size,
            agent_pos[0] * self.cell_size,
            self.cell_size,
            self.cell_size,
        )
        pygame.draw.circle(
            self._canvas,
            self.agent_color,
            agent_rect.center,
            self.cell_size // 2 - 2,
        )

        if on_loc_idx != -1:
            self._draw_text_in_cell(
                str(on_loc_idx),
                (loc_coords[on_loc_idx][0], loc_coords[on_loc_idx][1]),
                self.text_color_agent,
            )

    def _draw_text_in_cell(self, text, pos_rc, color):
        rect = pygame.Rect(
            pos_rc[1] * self.cell_size,
            pos_rc[0] * self.cell_size,
            self.cell_size,
            self.cell_size,
        )
        text_surface = self.font.render(text, True, color)
        self._canvas.blit(text_surface, text_surface.get_rect(center=rect.center))

    @override
    def get_action(self, key: int) -> jax.Array:
        """Gets an action from user input."""
        mapping = {
            pygame.K_d: 0,  # right
            pygame.K_s: 1,  # down
            pygame.K_a: 2,  # left
            pygame.K_w: 3,  # up
            pygame.K_SPACE: 4,  # stay
        }
        if key not in mapping:
            raise ValueError(f"Invalid key pressed: {key}")
        return jnp.array(mapping[key], dtype=jnp.int32)

    @override
    def _format_obs(self, obs: ObsFeatures) -> str:
        """Formats the observations into a string."""
        lines = []
        with np.printoptions(precision=2, suppress=True, linewidth=200):
            agent_grid = obs.features[..., 0]
            radiation_grid = obs.features[..., 1]
            lines.append("Agent Location Grid:\n")
            lines.append(f"{agent_grid.astype(int)}\n")
            lines.append("Radiation Grid:\n")
            lines.append(f"{radiation_grid}\n")
        return "".join(lines)

    # `_format_propositions` and `_format_reach_avoid` are not overridden: `BaseRenderer`
    # formats both off the alphabet. The overrides that used to live here read `pred_idx == 0` and
    # `params[1:3]` -- the alphabet's layout transcribed by hand, which the predicate-keyed params
    # tuple has since made both wrong and unnecessary.
