from collections.abc import Mapping
from typing import override

import equinox as eqx
import jax
import jax.numpy as jnp

from platoltl.alg.common.samplers.pred_inst_sampler import PredInstSampler
from platoltl.environments.param_sampling import apply_domain_offset, draw_with_pins
from platoltl.environments.predicates import Alphabet, FixedParams
from platoltl.environments.rgb_xy_warehouse_env.rgb_xy_warehouse_env import EnvState


class RGBXYWarehouseEnvSampler(PredInstSampler[EnvState]):
    """Draws ``has(r,g,b)`` and ``xy(x,y)`` instances, then stocks a warehouse realising them.

    The two predicates need the world in opposite ways:

    * ``has`` is real. A coloured object exists in the warehouse whether or not a task names it, so
      naming ``has(1, 0, 0)`` is a claim about the world's stock — the palette must contain that
      colour, or the task is unachievable. The named colours are the first ``count("has")`` entries
      of the palette, and the world's remaining stock fills the rest.
    * ``xy`` is artificial. A target position is not a thing in the warehouse, only a way of naming
      a place, so the parameters are the circles and there is nothing to reconcile.

    The palette is one draw, not two. The named colours and the unnamed remainder are separated
    against each other as a single set; drawing the named ones first is a greedy split that can
    strand an infeasible remainder and biases the two groups' distributions differently.

    The palette is drawn here rather than in ``_sample_reset``, so it is shared across the reset fan-out
    (one goal expands to N worlds via a vmap over keys). Drawing it per-world would put a rejection
    loop under ``vmap`` with per-lane exhaustion, and the colour a task refers to should not vary
    between the worlds that task is evaluated in.
    """

    num_colors: int  # the world's stock; >= count("has") -- `supply`, not `cap`
    objects_per_color: int
    rgb_offset: float

    def __init__(
        self,
        alphabet: Alphabet,
        num_colors: int,
        objects_per_color: int,
        rgb_offset: float = 0.0,
        state_type: type = EnvState,
    ):
        super().__init__(alphabet, state_type)
        self.num_colors = num_colors
        self.objects_per_color = objects_per_color
        self.rgb_offset = rgb_offset

    @eqx.filter_jit
    @override
    def sample(
        self,
        key: jax.Array,
        fixed: Mapping[str, FixedParams] | None = None,
    ) -> tuple[EnvState, tuple]:
        key_rgb, key_pos, key_offset = jax.random.split(key, 3)
        fixed = fixed or {}

        num_named = self.alphabet.count("has")
        rgb_domain = self.alphabet.spec("has").args[0]
        pos_domain = self.alphabet.spec("xy").args[0]

        # One joint draw over the whole palette: the colours the task names, plus the stock it does
        # not. Which is which is bookkeeping applied after the draw, not a sampling distinction --
        # the named ones are the first `num_named`, which is what lets a pin on `_has_1_` address
        # this longer draw at all.
        palette = draw_with_pins(
            key_rgb,
            rgb_domain,
            self.num_colors,
            fixed.get("has"),
            what="object colours",
        )

        circle_centers = draw_with_pins(
            key_pos,
            pos_domain,
            self.alphabet.count("xy"),
            fixed.get("xy"),
            what="circle centres",
        )

        params = self.alphabet.build_params(
            has={"rgb_0": palette[:num_named]},
            xy={"pos_0": circle_centers},
        )

        # The objects realise the palette rather than reproducing it exactly: each is displaced by
        # a bounded ball, so a policy cannot rely on an exact colour match. `rgb_offset = 0` (the
        # default) makes this the identity.
        object_rgbs = jnp.repeat(palette, self.objects_per_color, axis=0)
        object_rgbs = apply_domain_offset(
            key_offset, object_rgbs, rgb_domain, self.rgb_offset
        )

        return self._partial_state(params, object_rgbs=object_rgbs), params
