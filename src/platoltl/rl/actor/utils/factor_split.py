"""Split a policy's score into the factor held exploration noise drives and the fresh ones.

A policy distribution is a product of a continuous factor, which held noise drives, and
factors drawn afresh every step (a discrete sub-action, the epsilon decision). Each split
returns `(held, fresh)` with `held + fresh` equal to the unsplit quantity. A distribution
opts in by defining `split_log_prob` and `split_entropy`; any other is wholly held.
"""

import distrax
import jax
import jax.numpy as jnp


def _check_splittable(dist: distrax.Distribution) -> None:
    if isinstance(dist, distrax.Joint) and not hasattr(dist, "split_log_prob"):
        raise TypeError(
            f"{type(dist).__name__} is a joint with no `split_log_prob`, so its fresh factors "
            "would be scored as held. Build it as a MaskedDiscreteJoint."
        )


def split_log_prob(dist: distrax.Distribution, value) -> tuple[jax.Array, jax.Array]:
    """`(held, fresh)` log_prob of `value`, summing to `dist.log_prob(value)`."""
    if hasattr(dist, "split_log_prob"):
        return dist.split_log_prob(value)
    _check_splittable(dist)
    log_prob = dist.log_prob(value)
    return log_prob, jnp.zeros_like(log_prob)


def split_entropy(dist: distrax.Distribution) -> tuple[jax.Array, jax.Array]:
    """`(held, fresh)` entropy, summing to `dist.entropy()`."""
    if hasattr(dist, "split_entropy"):
        return dist.split_entropy()
    _check_splittable(dist)
    entropy = dist.entropy()
    return entropy, jnp.zeros_like(entropy)
