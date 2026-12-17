from collections.abc import Callable

import jax
import jax.numpy as jnp

from platoltl.alg.common.model.utils.proposition_embedding_mode import (
    PropositionEmbeddingMode,
)
from platoltl.environments.environment import PredInstParams

IndexEmbeddingFn = Callable[[jax.Array], jax.Array]
PredParamsEmbeddingFn = Callable[[PredInstParams], jax.Array]


def compute_proposition_embeddings(
    *,
    mode: PropositionEmbeddingMode,
    num_propositions: int,
    pred_inst_params: PredInstParams | None,
    placeholder_embedding_fn: IndexEmbeddingFn | None = None,
    param_embedding_fn: PredParamsEmbeddingFn | None = None,
) -> jax.Array:
    """Build per-proposition embeddings for the selected embedding mode.

    ``placeholder`` reads a learned row per proposition index; ``pred_inst``, ``shared`` and
    ``discrete`` all map the instance's own parameters to its embedding, so they share
    ``param_embedding_fn``.
    """
    if mode == "placeholder":
        if placeholder_embedding_fn is None:
            raise ValueError(
                "`placeholder_embedding_fn` is required for placeholder proposition embeddings."
            )
        proposition_indices = jnp.arange(num_propositions, dtype=jnp.int32)
        return jax.vmap(placeholder_embedding_fn)(proposition_indices)

    if mode in ("pred_inst", "shared", "discrete"):
        if pred_inst_params is None:
            raise ValueError(
                f"`pred_inst_params` is required for {mode} proposition embeddings."
            )
        if param_embedding_fn is None:
            raise ValueError(
                f"`param_embedding_fn` is required for {mode} proposition embeddings."
            )
        return param_embedding_fn(pred_inst_params)

    raise ValueError(f"Unsupported proposition embedding mode: {mode}.")


def gather_node_proposition_embeddings(
    proposition_embeddings: jax.Array,
    proposition_indices: jax.Array,
) -> jax.Array:
    """Gather proposition embeddings at node-level indices with -1 padding support."""
    is_prop = proposition_indices != -1
    safe_indices = jnp.maximum(0, proposition_indices)
    return proposition_embeddings[safe_indices] * is_prop[:, None]
