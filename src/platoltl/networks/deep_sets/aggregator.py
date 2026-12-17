from collections.abc import Callable

import equinox as eqx
import jax
import jax.numpy as jnp
from jax.nn.initializers import Initializer

from platoltl.networks.callable_module import CallableModule
from platoltl.networks.mlp import MLP

_SUPPORTED_AGGREGATORS = frozenset({"sum", "max", "min", "std"})


class AggregatorDeepSets(CallableModule):
    """Deep Sets with configurable pooling aggregators.

    Supports any combination of "sum", "max", "min", "std". Their outputs are
    concatenated before being passed to the MLP. A separate learned embedding
    handles the empty-set case.
    """

    empty_embedding: jax.Array  # (len(aggregators) * embedding_dim,)
    mlp: MLP
    _aggregators: tuple[str, ...] = eqx.field(static=True)
    _embedding_dim: int = eqx.field(static=True)

    def __init__(
        self,
        embedding_dim: int,
        out_size: int,
        hidden_sizes: list[int],
        aggregators: list[str] | None = None,
        activation: Callable[[jax.Array], jax.Array] = jax.nn.relu,
        weight_init: Initializer | None = None,
        bias_init: Initializer | None = jax.nn.initializers.zeros,
        *,
        key: jax.Array,
    ):
        if aggregators is None:
            aggregators = ["sum"]
        unknown = set(aggregators) - _SUPPORTED_AGGREGATORS
        if unknown:
            raise ValueError(
                f"Unsupported aggregators: {unknown}. "
                f"Supported: {_SUPPORTED_AGGREGATORS}"
            )
        self._aggregators = tuple(aggregators)
        self._embedding_dim = embedding_dim

        agg_input_dim = len(self._aggregators) * embedding_dim
        empty_key, mlp_key = jax.random.split(key)
        self.empty_embedding = jax.random.normal(empty_key, (agg_input_dim,))
        self.mlp = MLP(
            agg_input_dim,
            out_size,
            hidden_sizes,
            activation,
            weight_init,
            bias_init,
            final_layer_activation=True,
            key=mlp_key,
        )

    def __call__(self, x: jax.Array) -> jax.Array:
        """Input shape: (max_set_size, embedding_dim) with 0s for padding."""
        mask = jnp.any(x != 0, axis=-1)  # (max_set_size,)
        emb = jax.lax.cond(
            jnp.all(~mask),
            lambda: self.empty_embedding,
            lambda: self._aggregate(x, mask),
        )
        return self.mlp(emb)

    def _aggregate(self, x: jax.Array, mask: jax.Array) -> jax.Array:
        parts = []
        for agg in self._aggregators:
            if agg == "sum":
                parts.append(jnp.sum(x, axis=0))
            elif agg == "max":
                parts.append(jnp.max(jnp.where(mask[:, None], x, -jnp.inf), axis=0))
            elif agg == "min":
                parts.append(jnp.min(jnp.where(mask[:, None], x, jnp.inf), axis=0))
            elif agg == "std":
                n = jnp.sum(mask, dtype=jnp.float32)
                n_safe = jnp.maximum(n, 1.0)
                mean = jnp.sum(x, axis=0) / n_safe
                sq_diff = jnp.where(mask[:, None], (x - mean) ** 2, 0.0)
                variance = jnp.sum(sq_diff, axis=0) / n_safe
                parts.append(jnp.sqrt(variance + 1e-8))
        return jnp.concatenate(parts, axis=0)
