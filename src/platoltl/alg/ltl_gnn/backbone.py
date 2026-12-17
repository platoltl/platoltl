from math import prod
from typing import NamedTuple, cast, override

import equinox as eqx
import hydra
import jax
import jax.numpy as jnp
import jraph
from equinox import nn
from jaxtyping import PyTree
from omegaconf import DictConfig

from platoltl.alg.common.model.alphabet_lift import AlphabetLift
from platoltl.alg.common.model.param_embedding import (
    ParamEmbedding,
    build_param_embedding,
    model_goal_params,
)
from platoltl.alg.common.model.utils.proposition_embedding_mode import (
    PropositionEmbeddingMode,
    resolve_proposition_embedding_mode,
)
from platoltl.alg.common.model.utils.proposition_embeddings import (
    compute_proposition_embeddings,
)
from platoltl.alg.common.reach_avoid.jax_graph_reach_avoid_sequence import (
    JaxGraphReachAvoidSequence,
    NodeData,
)
from platoltl.environments.environment import PredInstParams
from platoltl.environments.predicates import Alphabet
from platoltl.environments.spaces import Struct
from platoltl.networks.conv_net import ConvNet
from platoltl.networks.gcn import GCN, NodeFeatures
from platoltl.networks.gru_cell import GRUCell
from platoltl.networks.mlp import MLP
from platoltl.networks.rgb_lidar_conv_net import RGBLidarConvNet
from platoltl.networks.utils.embedding import deterministic_lookup
from platoltl.rl.actor_critic import Backbone


class LTLGNNBackbone(Backbone):
    env_net: MLP | ConvNet | RGBLidarConvNet
    prop_embedding: nn.Embedding | None
    type_embedding: nn.Embedding
    pred_inst_embedding: ParamEmbedding | None
    gcn: GCN
    gru: GRUCell

    feature_dim: int = eqx.field(static=True)
    prop_embedding_mode: str = eqx.field(static=True)
    requires_pred_inst_params: bool = eqx.field(static=True)
    alphabet: Alphabet = eqx.field(static=True)
    normalize_goal_params: bool = eqx.field(static=True)
    lift: AlphabetLift = eqx.field(static=True)
    _flatten_features: bool = eqx.field(static=True)
    deterministic: bool

    def __init__(
        self,
        obs_shape: tuple[int, ...] | Struct.Shape,
        alphabet: Alphabet,
        key: jax.Array,
        param_alphabet: Alphabet | None = None,
        **kwargs,
    ):
        config = DictConfig(kwargs)
        self.deterministic = bool(config.get("deterministic", True))
        self.alphabet = alphabet
        self.normalize_goal_params = bool(config.get("normalize_goal_params", False))
        prop_embedding_mode = resolve_proposition_embedding_mode(
            config.get("prop_emb_mode"),
            supported_modes=("placeholder", "pred_inst", "shared", "discrete"),
            default_mode="placeholder",
            algorithm_name="LTLGNNBackbone",
        )
        self.prop_embedding_mode = prop_embedding_mode
        self.requires_pred_inst_params = prop_embedding_mode != "placeholder"

        key, env_key = jax.random.split(key)
        is_placeholder = prop_embedding_mode == "placeholder"
        # Only a placeholder model has alphabet-sized parameters, so only it needs a lift; the
        # other modes admit any alphabet and take the identity.
        self.lift = AlphabetLift.build(
            alphabet, param_alphabet if is_placeholder else None
        )
        pred_size = self.lift.num_param_propositions * alphabet.total_param_dim
        is_conv = "ConvNet" in config.env_net._target_

        if is_conv:
            params = (
                {"obs_shape": obs_shape, "pred_size": pred_size}
                if is_placeholder
                else {"obs_shape": obs_shape}
            )
        elif is_placeholder:
            params = {
                "in_size": self._flatten_obs_shape(obs_shape),
                "pred_size": pred_size,
            }
        else:
            params = {"in_size": self._flatten_obs_shape(obs_shape)}
        self.env_net = hydra.utils.instantiate(config.env_net, **params, key=env_key)
        self._flatten_features = not is_conv

        (
            key,
            prop_emb_key,
            type_emb_key,
            rich_pred_key,
        ) = jax.random.split(key, 4)
        embedding_dim = config.sequence.embedding_dim
        # The proposition bank is the placeholder path's parameter and nothing else's: under
        # any other mode the embeddings come from the instance's own parameters and this table is
        # never indexed.
        # Allocated anyway it would be the model's only count-sized leaf, which is what pins a
        # checkpoint to the alphabet it trained under -- and eval sizes its alphabet from its own
        # formula set, so that is not the alphabet the model meets.
        self.prop_embedding = (
            nn.Embedding(
                num_embeddings=self.lift.num_param_propositions,
                embedding_size=embedding_dim,
                key=prop_emb_key,
            )
            if is_placeholder
            else None
        )
        num_node_types = 5  # AND, OR, NOT, EMPTY, EPSILON
        self.type_embedding = nn.Embedding(
            num_embeddings=num_node_types,
            embedding_size=embedding_dim,
            key=type_emb_key,
        )

        self.pred_inst_embedding = build_param_embedding(
            mode=cast(PropositionEmbeddingMode, prop_embedding_mode),
            config=config,
            alphabet=alphabet,
            prop_embedding_dim=embedding_dim,
            key=rich_pred_key,
            algorithm_name="LTLGNNBackbone",
            deterministic=self.deterministic,
        )

        key, gcn_key = jax.random.split(key)
        self.gcn = hydra.utils.instantiate(
            config.sequence.gcn,
            in_size=embedding_dim,
            out_size=embedding_dim,
            key=gcn_key,
        )

        key, gru_key = jax.random.split(key)
        self.gru = GRUCell(
            input_size=2 * embedding_dim,
            hidden_size=2 * embedding_dim,
            key=gru_key,
        )

        self.feature_dim = self.env_net.output_size + self.gru.hidden_size

    @property
    def num_propositions(self) -> int:
        return self.alphabet.num_propositions

    @override
    def compute_features(self, obs: PyTree) -> jax.Array:
        params = model_goal_params(
            self.alphabet, obs.goal.pred_inst_params, self.normalize_goal_params
        )
        if self.prop_embedding_mode == "placeholder":
            masked_flat = jax.vmap(self._compute_masked_flat_params)(
                obs.goal.seq, params
            )
            features = (
                self._flatten_features_fn(obs.features)
                if self._flatten_features
                else obs.features
            )
            x = jax.vmap(lambda f, p: self.env_net(f, masked_goal_params=p))(
                features, masked_flat
            )
        else:
            x = (
                self._flatten_features_fn(obs.features)
                if self._flatten_features
                else obs.features
            )
            x = jax.vmap(self.env_net)(x)

        if self.requires_pred_inst_params:
            emb = jax.vmap(self._compute_sequence_embedding, in_axes=(0, 0))(
                obs.goal.seq, params
            )
        else:
            emb = jax.vmap(self._compute_sequence_embedding, in_axes=(0, None))(
                obs.goal.seq, None
            )
        return jnp.concatenate([x, emb], axis=-1)

    def _compute_masked_flat_params(
        self, seq: JaxGraphReachAvoidSequence, pred_inst_params: PredInstParams
    ) -> jax.Array:
        all_prop_idx = jnp.concatenate(
            [
                seq.reach_graphs.nodes["prop_idx"].ravel(),
                seq.avoid_graphs.nodes["prop_idx"].ravel(),
            ]
        )
        used_mask = jnp.isin(
            jnp.arange(self.num_propositions, dtype=jnp.int32), all_prop_idx
        )
        # The padded dense view is materialised HERE and only here: this baseline path ravels the
        # whole array, so it needs a fixed width. `to_dense` is that layout's single definition.
        dense = self.alphabet.to_dense(pred_inst_params) * used_mask[:, None]
        return self.lift.lift_dense(dense).ravel()

    def _compute_sequence_embedding(
        self,
        seq: JaxGraphReachAvoidSequence,
        pred_inst_params: PredInstParams | None,
    ) -> jax.Array:
        reach_root_features = self._get_root_features(
            seq.reach_graphs, pred_inst_params
        )
        avoid_root_features = self._get_root_features(
            seq.avoid_graphs, pred_inst_params
        )

        reach_avoid = jnp.concatenate(
            [reach_root_features, avoid_root_features], axis=-1
        )
        h0 = jnp.zeros((self.gru.hidden_size,))

        def gru_step(
            carry: tuple[jax.Array, int], inputs: jax.Array
        ) -> tuple[tuple[jax.Array, int], None]:
            hidden, step = carry
            hidden = jax.lax.cond(
                step <= seq.depth, lambda: self.gru(inputs, hidden), lambda: hidden
            )
            return (hidden, step - 1), None

        max_seq_length = reach_avoid.shape[0]
        (final_hidden, _), _ = jax.lax.scan(
            gru_step, (h0, max_seq_length), reach_avoid, reverse=True, unroll=8
        )
        return final_hidden

    def _get_root_features(
        self, graph: jraph.GraphsTuple, pred_inst_params: PredInstParams | None
    ) -> jax.Array:
        nodes = cast(NodeData, graph.nodes)
        prop_idx = nodes["prop_idx"]
        type_idx = nodes["type_idx"]
        node_mask = nodes["mask"]

        proposition_embeddings = compute_proposition_embeddings(
            mode=cast(PropositionEmbeddingMode, self.prop_embedding_mode),
            num_propositions=self.num_propositions,
            pred_inst_params=pred_inst_params,
            placeholder_embedding_fn=self._embed_placeholder_prop,
            param_embedding_fn=self._compute_pred_inst_embeddings,
        )
        prop_emb = self._gather_embeddings(proposition_embeddings, prop_idx)

        is_type = type_idx != -1
        type_emb = (
            self._lookup(self.type_embedding, type_idx * is_type) * is_type[:, None]
        )

        node_features = (prop_emb + type_emb) * node_mask[:, None]

        graph_with_features = graph._replace(
            nodes={"features": node_features, "mask": node_mask}
        )
        processed_graph = self.gcn(graph_with_features)
        processed_nodes = cast(NodeFeatures, processed_graph.nodes)
        output_node_features = processed_nodes["features"]

        root_indices = jnp.concatenate([jnp.array([0]), jnp.cumsum(graph.n_node[:-1])])
        if self.deterministic:
            return deterministic_lookup(output_node_features, root_indices)
        return output_node_features[root_indices]

    def _embed_placeholder_prop(self, prop_idx: jax.Array) -> jax.Array:
        assert self.prop_embedding is not None
        return self._lookup(self.prop_embedding, self.lift.param_prop_rows(prop_idx))

    def _lookup(self, embedding: nn.Embedding, indices: jax.Array) -> jax.Array:
        if self.deterministic:
            return deterministic_lookup(embedding.weight, indices)
        return embedding.weight[indices]

    def _gather_embeddings(
        self, embeddings: jax.Array, indices: jax.Array
    ) -> jax.Array:
        is_valid = indices != -1
        safe_indices = jnp.maximum(0, indices)
        if self.deterministic:
            return deterministic_lookup(embeddings, safe_indices) * is_valid[:, None]
        return embeddings[safe_indices] * is_valid[:, None]

    def _compute_pred_inst_embeddings(
        self, pred_inst_params: PredInstParams
    ) -> jax.Array:
        assert self.pred_inst_embedding is not None
        return self.pred_inst_embedding(pred_inst_params)

    @staticmethod
    def _flatten_features_fn(features: NamedTuple) -> jax.Array:
        return jnp.concatenate(
            [v.reshape(v.shape[0], -1) for v in jax.tree.leaves(features)], axis=-1
        )

    @staticmethod
    def _flatten_obs_shape(features: tuple[int, ...] | Struct.Shape) -> int:
        if isinstance(features, tuple):
            return prod(features)
        else:
            leaves = jax.tree.leaves(features)
            return sum(prod(s) for leaf in leaves for s in leaf.values())
