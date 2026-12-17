from typing import cast

import jax.numpy as jnp
import pytest

from platoltl.alg.common.model.utils.proposition_embedding_mode import (
    PropositionEmbeddingMode,
)
from platoltl.alg.common.model.utils.proposition_embeddings import (
    compute_proposition_embeddings,
    gather_node_proposition_embeddings,
)
from platoltl.environments.environment import PredInstParams


def test_placeholder_embeddings_use_proposition_indices() -> None:
    def placeholder_fn(idx: jnp.ndarray) -> jnp.ndarray:
        return jnp.array([idx, idx + 10], dtype=jnp.int32)

    embeddings = compute_proposition_embeddings(
        mode="placeholder",
        num_propositions=3,
        pred_inst_params=None,
        placeholder_embedding_fn=placeholder_fn,
    )

    expected = jnp.array(
        [
            [0, 10],
            [1, 11],
            [2, 12],
        ],
        dtype=jnp.int32,
    )
    assert jnp.array_equal(embeddings, expected)


def test_pred_inst_embeddings_use_custom_builder() -> None:
    # `PredInstParams` is the alphabet's predicate-keyed container: one block per predicate, each
    # block one array per argument slot. The builder is opaque to this function, so a plain nested
    # tuple standing in for two single-argument predicates is enough.
    pred_inst_params = (
        (jnp.array([[1.0, 2.0]], dtype=jnp.float32),),
        (jnp.array([[3.0, 4.0]], dtype=jnp.float32),),
    )

    def pred_inst_fn(params: PredInstParams) -> jnp.ndarray:
        return jnp.concatenate(
            [jnp.sum(block[0], axis=-1, keepdims=True) for block in params], axis=0
        )

    embeddings = compute_proposition_embeddings(
        mode="pred_inst",
        num_propositions=2,
        pred_inst_params=pred_inst_params,
        param_embedding_fn=pred_inst_fn,
    )

    expected = jnp.array([[3.0], [7.0]], dtype=jnp.float32)
    assert jnp.array_equal(embeddings, expected)


def test_pred_inst_mode_errors_without_params() -> None:
    with pytest.raises(
        ValueError, match="`pred_inst_params` is required for pred_inst"
    ):
        compute_proposition_embeddings(
            mode=cast(PropositionEmbeddingMode, "pred_inst"),
            num_propositions=2,
            pred_inst_params=None,
        )


def test_gather_node_embeddings_masks_padding_indices() -> None:
    proposition_embeddings = jnp.array(
        [
            [10.0, 11.0],
            [20.0, 21.0],
            [30.0, 31.0],
        ],
        dtype=jnp.float32,
    )
    proposition_indices = jnp.array([2, -1, 0, 1], dtype=jnp.int32)

    node_embeddings = gather_node_proposition_embeddings(
        proposition_embeddings,
        proposition_indices,
    )

    expected = jnp.array(
        [
            [30.0, 31.0],
            [0.0, 0.0],
            [10.0, 11.0],
            [20.0, 21.0],
        ],
        dtype=jnp.float32,
    )
    assert jnp.array_equal(node_embeddings, expected)
