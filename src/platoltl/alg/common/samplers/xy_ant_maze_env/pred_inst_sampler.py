from collections.abc import Mapping
from typing import override

import equinox as eqx
import jax

from platoltl.alg.common.samplers.pred_inst_sampler import PredInstSampler
from platoltl.environments.predicates import Alphabet, FixedParams
from platoltl.environments.xy_ant_maze_env.xy_ant_maze_env import (
    ResetDescriptor,
    draw_goals,
)


class XYAntMazeEnvSampler(PredInstSampler[ResetDescriptor]):
    """Draws the `xy` goals clear of the maze walls; the reset places the Ant around them."""

    wall_clearance: float

    def __init__(
        self,
        alphabet: Alphabet,
        wall_clearance: float,
        state_type: type = ResetDescriptor,
    ):
        super().__init__(alphabet, state_type)
        self.wall_clearance = wall_clearance

    @eqx.filter_jit
    @override
    def sample(
        self,
        key: jax.Array,
        fixed: Mapping[str, FixedParams] | None = None,
    ) -> tuple[ResetDescriptor, tuple]:
        params = draw_goals(key, self.alphabet, self.wall_clearance, fixed)
        return self._partial_state(params), params
