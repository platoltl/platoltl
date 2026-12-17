"""Deterministic embedding lookup via custom VJP.

The standard embedding gather (weight[indices]) is non-deterministic under
--xla_gpu_deterministic_ops=true because the backward pass uses scatter-add
with duplicate indices. The one_hot @ weight trick avoids scatter-add but
triggers the large-K cuBLAS determinism penalty (~345x slower).

This module provides deterministic_lookup, which uses jax.lax.fori_loop in
the backward to accumulate gradients via masked sum — standard reductions,
unaffected by the XLA flag, and fast for small num_embeddings.
"""

import jax
import jax.numpy as jnp


@jax.custom_vjp
def deterministic_lookup(weight: jax.Array, indices: jax.Array) -> jax.Array:
    """Gather rows from weight by indices. Backward accumulates via masked sum."""
    return weight[indices]


def _fwd(weight: jax.Array, indices: jax.Array):
    return weight[indices], (weight.shape[0], weight.shape[-1], indices)


def _bwd(res, g: jax.Array):
    n, d, indices = res

    def step(k, d_weight):
        mask = indices == k
        grad_k = jnp.sum(
            jnp.where(mask[..., None], g, 0.0), axis=tuple(range(indices.ndim))
        )
        return d_weight.at[k].set(grad_k)

    d_weight = jax.lax.fori_loop(0, n, step, jnp.zeros((n, d), dtype=g.dtype))
    return d_weight, None


deterministic_lookup.defvjp(_fwd, _bwd)
