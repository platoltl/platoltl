from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp

from platoltl.environments.environment import EnvTransition
from platoltl.environments.spaces import Space
from platoltl.environments.wrappers.wrapper import EnvWrapper, WrapperState


class LabelFlipWrapper[
    TEnvParams,
    TObsFeatures: NamedTuple,
    TResetOptions: NamedTuple,
    TObsSpace: Space,
](EnvWrapper[TEnvParams, TObsFeatures, TResetOptions, TObsSpace]):
    """Corrupts each step's proposition labels with independent Bernoulli flips.

    Every proposition that is false turns true with probability `p_fp`, and every proposition
    that is true turns false with probability `p_fn`, independently per proposition and per step.
    The result is then projected onto the alphabet's assignment set: where a predicate ends up
    with more true instances than its `cap`, the instances that were true before flipping are kept
    first and the remaining capacity goes to flipped ones uniformly at random. Without the
    projection a flip could emit an assignment the automaton has no row for.

    Only `transition.propositions` changes. Observation, reward, robustness and
    `compute_propositions_clean` read the unflipped state. Reset-time labels are not flipped.
    The wrapper keeps no state.
    """

    p_fp: float
    p_fn: float

    def __init__(self, env, p_fp: float, p_fn: float):
        if not (0.0 <= p_fp <= 1.0 and 0.0 <= p_fn <= 1.0):
            raise ValueError(
                f"Label-flip rates must lie in [0, 1]; got p_fp={p_fp}, p_fn={p_fn}."
            )
        super().__init__(env)
        self.p_fp = p_fp
        self.p_fn = p_fn

    @eqx.filter_jit
    def step(
        self,
        key: jax.Array,
        state: WrapperState,
        action: int | float | jax.Array,
        params: TEnvParams,
    ) -> EnvTransition[WrapperState, TObsFeatures]:
        key, flip_key = jax.random.split(key)
        transition = super().step(key, state, action, params)
        return transition._replace(
            propositions=self.flip(flip_key, transition.propositions)
        )

    def flip(self, key: jax.Array, propositions: jax.Array) -> jax.Array:
        """Flipped, cap-projected copy of a `(num_propositions,)` index vector, -1 padded."""
        alphabet = self.alphabet
        n = alphabet.num_propositions
        index = jnp.arange(n, dtype=jnp.int32)
        clean = jnp.any(propositions[:, None] == index[None, :], axis=0)

        flip_key, tie_key = jax.random.split(key)
        u = jax.random.uniform(flip_key, (n,))
        noisy = jnp.where(clean, u >= self.p_fn, u < self.p_fp)

        block, cap = [], []
        for i, (pred, count) in enumerate(
            zip(alphabet.predicates, alphabet.counts, strict=True)
        ):
            block += [i] * count
            cap += [pred.cap] * count
        block = jnp.array(block, dtype=jnp.int32)
        cap = jnp.array(cap, dtype=jnp.int32)

        # Originally-true instances outrank flipped ones; ties within a tier break at random.
        score = jnp.where(
            noisy, clean.astype(jnp.float32) + jax.random.uniform(tie_key, (n,)), -1.0
        )
        outranked_by = (score[None, :] > score[:, None]) & (
            block[None, :] == block[:, None]
        )
        keep = noisy & (jnp.sum(outranked_by, axis=1) < cap)
        return jnp.sort(jnp.where(keep, index, -1), descending=True)
