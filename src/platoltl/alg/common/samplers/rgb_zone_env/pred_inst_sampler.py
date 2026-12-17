from collections.abc import Mapping
from typing import override

import equinox as eqx
import jax
import jax.numpy as jnp

from platoltl.alg.common.samplers.pred_inst_sampler import PredInstSampler
from platoltl.environments.param_sampling import apply_domain_offset, draw_with_pins
from platoltl.environments.predicates import Alphabet, FixedParams
from platoltl.environments.rgb_zone_env.rgb_zone_env import EnvState


class RGBZoneEnvSampler(PredInstSampler[EnvState]):
    """Draws ``at(r,g,b)`` instances, then paints a world of zones realising them.

    ``at`` is real: coloured zones exist whether or not a task names one, so naming ``at(1, 0, 0)``
    is a claim about the world's palette — there must be a red zone, or the task is unachievable.
    The named colours are part of the same draw that fills the rest of the world's stock, and the
    zones are painted from the result.

    The palette is one draw, not two. The named colours and the unnamed remainder are separated
    against each other as a single set; drawing the named ones first is a greedy split that can
    strand an infeasible remainder and biases the two groups' distributions differently.

    The palette is drawn here rather than in ``_sample_reset``, so it is shared across the reset fan-out
    (one goal expands to N worlds via a vmap over keys). Drawing it per-world would put a rejection
    loop under ``vmap`` with per-lane exhaustion, and the colour a task refers to should not vary
    between the worlds that task is evaluated in.
    """

    num_idxs: int  # the world's stock of colours; >= count("at") -- `supply`, not `cap`
    zones_per_idx: int
    # "Imperfect grounding" ablation: each zone's colour is displaced from its palette anchor by a
    # bounded isotropic RGB-ball offset while the predicate parameter stays PINNED to the anchor,
    # so a policy cannot rely on an exact colour match. 0.0 (the default) is the identity. Kept
    # under the labelling tolerance this probes grounding robustness, not label error.
    rgb_offset: float

    def __init__(
        self,
        alphabet: Alphabet,
        num_idxs: int,
        zones_per_idx: int,
        rgb_offset: float = 0.0,
        state_type: type = EnvState,
    ):
        super().__init__(alphabet, state_type)
        self.num_idxs = num_idxs
        self.zones_per_idx = zones_per_idx
        self.rgb_offset = rgb_offset

    @eqx.filter_jit
    @override
    def sample(
        self,
        key: jax.Array,
        fixed: Mapping[str, FixedParams] | None = None,
    ) -> tuple[EnvState, tuple]:
        key_rgb, key_offset = jax.random.split(key)
        fixed = fixed or {}

        num_named = self.alphabet.count("at")
        rgb_domain = self.alphabet.spec("at").args[0]

        # One joint draw over the whole palette: the colours the task names, plus the stock it
        # does not. Which is which is bookkeeping applied after the draw, not a sampling
        # distinction -- the named ones are the first `num_named`, which is what lets a pin on
        # `_at_1_` address this longer draw at all.
        palette = draw_with_pins(
            key_rgb,
            rgb_domain,
            self.num_idxs,
            fixed.get("at"),
            what="zone colours",
        )

        params = self.alphabet.build_params(at={"rgb_0": palette[:num_named]})

        zone_rgbs = jnp.repeat(palette, self.zones_per_idx, axis=0)
        zone_rgbs = apply_domain_offset(
            key_offset, zone_rgbs, rgb_domain, self.rgb_offset
        )

        return self._partial_state(params, zone_rgbs=zone_rgbs), params
