from collections.abc import Mapping
from typing import override

import equinox as eqx
import jax
import jax.numpy as jnp

from platoltl.alg.common.samplers.pred_inst_sampler import PredInstSampler
from platoltl.environments.franka_cubes_env.franka_cubes_env import ResetDescriptor
from platoltl.environments.franka_cubes_env.kinematics import (
    HOME_QPOS,
    pose_matrix,
    solve_ik_sweep,
)
from platoltl.environments.param_sampling import apply_domain_offset, draw_with_pins
from platoltl.environments.predicates import Alphabet, FixedParams
from platoltl.utils.rotation import rpy_to_matrix


def _reference_offsets(keepout: float) -> jax.Array:
    """Offsets from the centre of the `pos` draw region the orientation filter tests, in metres.

    The centre and one keepout along each horizontal direction: the position draw needs room for
    points that far apart, so an orientation reachable at the centre alone is not enough. Height is
    left out -- the arm's reach varies far less with it than with reach and lateral swing.
    """
    return jnp.array(
        [
            [0.0, 0.0, 0.0],
            [keepout, 0.0, 0.0],
            [-keepout, 0.0, 0.0],
            [0.0, keepout, 0.0],
            [0.0, -keepout, 0.0],
        ]
    )


class FrankaCubesEnvSampler(PredInstSampler[ResetDescriptor]):
    """Draws ``pos``, ``rot`` and ``has`` instances, then stocks the floor to realise the colours.

    ``pos`` and ``rot`` are artificial and ``has`` is real, as in `RGBXYWarehouseEnvSampler`: a
    coloured cube exists whether or not a task names it, so naming ``has(1, 0, 0)`` is a claim the
    world must honour, while a target pose is only a way of naming a place.

    What is new here is that ``pos`` and ``rot`` are not independent. A task may conjoin any target
    position with any target orientation, so every drawn pair has to be one the arm can actually
    take; the domains cannot express that, since reachability is a joint property of the two. The
    draws therefore carry an `accept` filter each:

    * a ``rot`` candidate must be reachable across `_reference_offsets`, a cross of points one
      keepout apart about the centre of the ``pos`` draw region;
    * a ``pos`` candidate must be reachable at every orientation already drawn.

    The orientation filter is what makes the position draw tractable rather than merely faster. An
    orientation reachable only in a thin slice of the workspace leaves no room for a separated set
    of positions at all, and no candidate budget rescues a draw that has no solution. The cross is
    the requirement stated as a test: positions have to be `pos_keepout` apart, so an admissible
    orientation has to be reachable that far from the centre in each direction.

    Orientations are drawn first because they are the scarce parameter: the filter they impose on
    positions is the strong one, and rejecting there is cheap.

    Fully pinned values bypass both filters, as `draw_with_pins` guarantees: a pin is the task's
    commitment, so a task naming an unreachable pose surfaces as an exhausted draw rather than as a
    world quietly answering a different question. A partially pinned value is still a draw in its
    free dimensions, so its realised value must pass the filters.
    """

    num_colors: int  # the world's stock; >= count("has") -- `supply`, not `cap`
    cubes_per_color: int
    rgb_offset: float

    def __init__(
        self,
        alphabet: Alphabet,
        num_colors: int,
        cubes_per_color: int,
        rgb_offset: float = 0.0,
        state_type: type = ResetDescriptor,
    ):
        super().__init__(alphabet, state_type)
        self.num_colors = num_colors
        self.cubes_per_color = cubes_per_color
        self.rgb_offset = rgb_offset

    @eqx.filter_jit
    @override
    def sample(
        self,
        key: jax.Array,
        fixed: Mapping[str, FixedParams] | None = None,
    ) -> tuple[ResetDescriptor, tuple]:
        key_rot, key_pos, key_rgb, key_offset = jax.random.split(key, 4)
        fixed = fixed or {}

        num_named = self.alphabet.count("has")
        pos_domain = self.alphabet.spec("pos").args[0]
        rot_domain = self.alphabet.spec("rot").args[0]
        rgb_domain = self.alphabet.spec("has").args[0]
        home = jnp.asarray(HOME_QPOS)
        centre = (
            jnp.asarray(pos_domain.draw_low) + jnp.asarray(pos_domain.draw_high)
        ) / 2
        references = centre + _reference_offsets(pos_domain.keepout)

        def reachable(position: jax.Array, rpy: jax.Array) -> jax.Array:
            _, ok = solve_ik_sweep(pose_matrix(position, rpy_to_matrix(rpy)), home)
            return ok

        rot_targets = draw_with_pins(
            key_rot,
            rot_domain,
            self.alphabet.count("rot"),
            fixed.get("rot"),
            accept=lambda rpy: jnp.all(
                jax.vmap(reachable, in_axes=(0, None))(references, rpy)
            ),
            what="target orientations",
        )
        pos_targets = draw_with_pins(
            key_pos,
            pos_domain,
            self.alphabet.count("pos"),
            fixed.get("pos"),
            accept=lambda position: jnp.all(
                jax.vmap(reachable, in_axes=(None, 0))(position, rot_targets)
            ),
            what="target positions",
        )

        # One joint draw over the whole palette: the colours the task names, plus the stock it does
        # not. The named ones are the leading `num_named`, which is what lets a pin on `_has_1_`
        # address this longer draw at all.
        palette = draw_with_pins(
            key_rgb,
            rgb_domain,
            self.num_colors,
            fixed.get("has"),
            what="cube colours",
        )

        params = self.alphabet.build_params(
            pos={"pos_0": pos_targets},
            rot={"rot_0": rot_targets},
            has={"rgb_0": palette[:num_named]},
        )

        # The cubes realise the palette rather than reproducing it exactly: each is displaced by a
        # bounded ball, so a policy cannot rely on an exact colour match. `rgb_offset = 0` (the
        # default) makes this the identity.
        cube_rgbs = jnp.repeat(palette, self.cubes_per_color, axis=0)
        cube_rgbs = apply_domain_offset(
            key_offset, cube_rgbs, rgb_domain, self.rgb_offset
        )

        return self._partial_state(params, cube_rgbs=cube_rgbs), params
