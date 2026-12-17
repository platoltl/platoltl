from collections.abc import Callable
from typing import override

import equinox as eqx
import jax
import jax.numpy as jnp
import jraph
from equinox import nn
from jax.nn.initializers import Initializer

from platoltl.alg.ltl2action.closure.jax_formula_closure import JaxFormulaGraph
from platoltl.networks.callable_module import CallableModule
from platoltl.networks.utils.embedding import deterministic_lookup
from platoltl.networks.utils.network import make_linear


class RGCN(CallableModule):
    """A Relational Graph Convolutional Network (RGCN)."""

    # we share layers across message passing steps for each relation type, following
    # the LTL2Action paper.
    linears: list[nn.Linear]
    self_loop: nn.Linear
    num_layers: int
    activation: Callable[[jax.Array], jax.Array]
    deterministic: bool

    def __init__(  # noqa: PLR0913
        self,
        in_size: int,
        out_size: int,
        num_layers: int,
        num_relations: int,
        activation: Callable[[jax.Array], jax.Array] = jax.nn.relu,
        weight_init: Initializer | None = jax.nn.initializers.glorot_uniform(),
        bias_init: Initializer | None = jax.nn.initializers.zeros,
        *,
        deterministic: bool = True,
        key: jax.Array,
        **kwargs,  # noqa: ARG002
    ):
        if in_size != out_size:
            raise ValueError("RGCN requires in_size == out_size for weight sharing.")
        key, self_loop_key = jax.random.split(key)
        self.self_loop = make_linear(
            in_size + out_size,
            out_size,
            weight_init,
            bias_init,
            key=self_loop_key,
        )
        linear_keys = jax.random.split(key, num_relations)
        self.linears = [
            make_linear(
                in_size + out_size,
                out_size,
                weight_init,
                bias_init,
                key=linear_keys[i],
            )
            for i in range(num_relations)
        ]
        self.activation = activation
        self.num_layers = num_layers
        self.deterministic = deterministic

    def _update(
        self, graph: JaxFormulaGraph, features: jax.Array, original_features: jax.Array
    ) -> jax.Array:
        """Performs a single RGCN message-passing step."""
        node_mask = graph.node_mask
        edge_mask = graph.edge_mask
        total_num_nodes = graph.nodes.shape[0]

        features = jnp.concatenate([features, original_features], axis=-1)
        features = jnp.where(node_mask[:, None], features, 0.0)
        new_features = jnp.zeros_like(original_features)

        if self.deterministic:
            adj_t = jax.nn.one_hot(
                graph.edges[:, 1], total_num_nodes
            ).T  # (total_num_nodes, num_edges)

        for rel_type, layer in enumerate(self.linears):
            rel_edge_mask = jnp.logical_and(edge_mask, (graph.edge_types == rel_type))
            if self.deterministic:
                messages = deterministic_lookup(features, graph.edges[:, 0])
            else:
                messages = features[graph.edges[:, 0]]
            messages = jnp.where(rel_edge_mask[:, None], messages, 0.0)
            if self.deterministic:
                node_degree = adj_t @ rel_edge_mask.astype(jnp.float32)
                aggr = adj_t @ messages
            else:
                node_degree = jraph.segment_sum(
                    rel_edge_mask.astype(jnp.float32),
                    graph.edges[:, 1],
                    num_segments=total_num_nodes,
                )
                aggr = jraph.segment_sum(
                    messages, graph.edges[:, 1], num_segments=total_num_nodes
                )
            norm = aggr / node_degree[:, None].clip(min=1.0)
            updated_features = jax.vmap(layer)(norm)
            new_features += updated_features

        new_features += jax.vmap(self.self_loop)(features)
        return new_features

    @override
    @eqx.filter_jit
    def __call__(self, graph: JaxFormulaGraph, features: jax.Array) -> jax.Array:
        """Processes the graph through all RGCN layers.

        Args:
            graph: A single (non-batched) JaxFormulaGraph.
            features: Initial node features (shape: [num_nodes, in_size]).

        Returns:
            features: Final node features (shape: [num_nodes, out_size]).
        """

        def layer(_, current_features):
            current_features = self._update(graph, current_features, features)
            current_features = self.activation(current_features)
            current_features = jnp.where(
                graph.node_mask[:, None], current_features, 0.0
            )
            return current_features

        return jax.lax.fori_loop(0, self.num_layers, layer, features, unroll=True)
