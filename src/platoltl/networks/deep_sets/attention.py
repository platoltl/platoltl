from collections.abc import Callable

import equinox as eqx
import jax
import jax.numpy as jnp
from jax.nn.initializers import Initializer

from platoltl.networks.callable_module import CallableModule
from platoltl.networks.mlp import MLP


class AttentionDeepSets(CallableModule):
    """Deep Sets with single-head attention pooling.

    A learned query vector attends over the set elements with content-based
    weights, preserving whole-element identity rather than summing blindly.
    Padding positions (all-zero rows) are excluded via -inf masking.
    A separate learned embedding handles the empty-set case.
    """

    query: jax.Array  # (embedding_dim,)
    empty_embedding: jax.Array  # (embedding_dim,) — in MLP input space
    mlp: MLP
    _embedding_dim: int = eqx.field(static=True)

    def __init__(
        self,
        embedding_dim: int,
        out_size: int,
        hidden_sizes: list[int],
        activation: Callable[[jax.Array], jax.Array] = jax.nn.relu,
        weight_init: Initializer | None = None,
        bias_init: Initializer | None = jax.nn.initializers.zeros,
        *,
        key: jax.Array,
    ):
        query_key, empty_key, mlp_key = jax.random.split(key, 3)
        self.query = jax.random.normal(query_key, (embedding_dim,))
        self.empty_embedding = jax.random.normal(empty_key, (embedding_dim,))
        self.mlp = MLP(
            embedding_dim,
            out_size,
            hidden_sizes,
            activation,
            weight_init,
            bias_init,
            final_layer_activation=True,
            key=mlp_key,
        )
        self._embedding_dim = embedding_dim

    def __call__(self, x: jax.Array) -> jax.Array:
        """Input shape: (max_set_size, embedding_dim) with 0s for padding."""
        mask = jnp.any(x != 0, axis=-1)  # (max_set_size,)
        emb = jax.lax.cond(
            jnp.all(~mask),
            lambda: self.empty_embedding,
            lambda: self._attend(x, mask),
        )
        return self.mlp(emb)

    def _attend(self, x: jax.Array, mask: jax.Array) -> jax.Array:
        scale = jnp.sqrt(float(self._embedding_dim))
        raw_scores = x @ self.query / scale  # (max_set_size,)
        masked_scores = jnp.where(mask, raw_scores, -jnp.inf)
        weights = jax.nn.softmax(masked_scores)  # (max_set_size,)
        return weights @ x  # (embedding_dim,)
