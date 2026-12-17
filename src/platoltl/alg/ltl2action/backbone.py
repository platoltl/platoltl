from math import prod
from typing import NamedTuple, cast, override

import equinox as eqx
import hydra
import jax
import jax.numpy as jnp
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
from platoltl.alg.ltl2action.closure.jax_formula_closure import JaxFormulaGraph
from platoltl.environments.environment import PredInstParams
from platoltl.environments.predicates import Alphabet
from platoltl.environments.spaces import Struct
from platoltl.networks.conv_net import ConvNet
from platoltl.networks.mlp import MLP
from platoltl.networks.rgb_lidar_conv_net import RGBLidarConvNet
from platoltl.networks.rgcn import RGCN
from platoltl.networks.utils.embedding import deterministic_lookup
from platoltl.rl.actor_critic import Backbone


class LTL2ActionBackbone(Backbone):
    env_net: MLP | ConvNet | RGBLidarConvNet
    prop_embedding: nn.Embedding | None
    op_embedding: nn.Embedding
    pred_inst_embedding: ParamEmbedding | None
    rgcn: RGCN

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
            algorithm_name="LTL2ActionBackbone",
        )
        self.prop_embedding_mode = prop_embedding_mode
        self.requires_pred_inst_params = prop_embedding_mode != "placeholder"

        is_placeholder = prop_embedding_mode == "placeholder"
        # Only a placeholder model has alphabet-sized parameters, so only it needs a lift; the
        # other modes admit any alphabet and take the identity.
        self.lift = AlphabetLift.build(
            alphabet, param_alphabet if is_placeholder else None
        )
        pred_size = self.lift.num_param_propositions * alphabet.total_param_dim

        key, env_key = jax.random.split(key)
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
            op_emb_key,
            rich_pred_key,
        ) = jax.random.split(key, 4)
        embedding_dim = config.rgcn.embedding_dim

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
        self.op_embedding = nn.Embedding(
            num_embeddings=8,
            embedding_size=embedding_dim,
            key=op_emb_key,
        )

        self.pred_inst_embedding = build_param_embedding(
            mode=cast(PropositionEmbeddingMode, prop_embedding_mode),
            config=config,
            alphabet=alphabet,
            prop_embedding_dim=embedding_dim,
            key=rich_pred_key,
            algorithm_name="LTL2ActionBackbone",
            deterministic=self.deterministic,
        )

        key, rgcn_key = jax.random.split(key)
        self.rgcn = hydra.utils.instantiate(
            config.rgcn,
            in_size=embedding_dim,
            out_size=embedding_dim,
            num_relations=3,
            key=rgcn_key,
        )

        self.feature_dim = self.env_net.output_size + embedding_dim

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
                obs.goal.graph, params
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
            emb = jax.vmap(self._compute_root_features, in_axes=(0, 0))(
                obs.goal.graph, params
            )
        else:
            emb = jax.vmap(self._compute_root_features, in_axes=(0, None))(
                obs.goal.graph, None
            )
        return jnp.concatenate([x, emb], axis=-1)

    def _compute_masked_flat_params(
        self, graph: JaxFormulaGraph, pred_inst_params: PredInstParams
    ) -> jax.Array:
        used_mask = jnp.isin(
            jnp.arange(self.num_propositions, dtype=jnp.int32), graph.prop_idx
        )
        # The padded dense view is materialised HERE and only here: this baseline path ravels the
        # whole array, so it needs a fixed width. `to_dense` is that layout's single definition.
        dense = self.alphabet.to_dense(pred_inst_params) * used_mask[:, None]
        return self.lift.lift_dense(dense).ravel()

    def _compute_root_features(
        self,
        graph: JaxFormulaGraph,
        pred_inst_params: PredInstParams | None,
    ) -> jax.Array:
        proposition_embeddings = compute_proposition_embeddings(
            mode=cast(PropositionEmbeddingMode, self.prop_embedding_mode),
            num_propositions=self.num_propositions,
            pred_inst_params=pred_inst_params,
            placeholder_embedding_fn=self._embed_placeholder_prop,
            param_embedding_fn=self._compute_pred_inst_embeddings,
        )
        prop_emb = self._gather_embeddings(proposition_embeddings, graph.prop_idx)

        is_op = graph.op_idx != -1
        op_indices = jnp.maximum(graph.op_idx, 0)
        op_emb = self._lookup(self.op_embedding, op_indices) * is_op[:, None]

        embeddings = (prop_emb + op_emb) * graph.node_mask[:, None]
        features = self.rgcn(graph, embeddings)
        return features[0]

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
