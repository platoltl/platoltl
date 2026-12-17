from math import prod
from typing import NamedTuple, override

import equinox as eqx
import hydra
import jax
import jax.numpy as jnp
from equinox import nn
from jaxtyping import PyTree
from omegaconf import DictConfig

from platoltl.alg.common.model.alphabet_lift import AlphabetLift
from platoltl.alg.common.model.param_embedding import model_goal_params
from platoltl.alg.common.model.utils.proposition_embedding_mode import (
    resolve_proposition_embedding_mode,
)
from platoltl.alg.common.reach_avoid.jax_graph_reach_avoid_sequence import (
    JaxGraphReachAvoidSequence,
)
from platoltl.environments.environment import PredInstParams
from platoltl.environments.predicates import Alphabet
from platoltl.environments.spaces import Struct
from platoltl.networks.conv_net import ConvNet
from platoltl.networks.deep_sets import DeepSets
from platoltl.networks.gru_cell import GRUCell
from platoltl.networks.mlp import MLP
from platoltl.networks.rgb_lidar_conv_net import RGBLidarConvNet
from platoltl.networks.utils.embedding import deterministic_lookup
from platoltl.rl.actor_critic import Backbone


class DeepLTLBackbone(Backbone):
    """The DeepLTL baseline: assignment-set DeepSets over a reach/avoid sequence.

    Placeholder proposition embeddings only. DeepLTL embeds whole *assignments*, not propositions,
    so there is nowhere for a predicate-instance embedding to attach; its parameters reach the
    policy through the env net's flat masked-goal channel instead.
    """

    env_net: MLP | ConvNet | RGBLidarConvNet
    embedding: nn.Embedding
    deep_sets: DeepSets
    gru: GRUCell

    feature_dim: int = eqx.field(static=True)
    prop_embedding_mode: str = eqx.field(static=True)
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
        self.lift = AlphabetLift.build(alphabet, param_alphabet)

        self.prop_embedding_mode = resolve_proposition_embedding_mode(
            config.get("prop_emb_mode"),
            supported_modes=("placeholder",),
            default_mode="placeholder",
            algorithm_name="DeepLTLBackbone",
        )

        key, env_key = jax.random.split(key)
        pred_size = self.lift.num_param_propositions * alphabet.total_param_dim
        is_conv = "ConvNet" in config.env_net._target_

        params = (
            {"obs_shape": obs_shape, "pred_size": pred_size}
            if is_conv
            else {"in_size": self._flatten_obs_shape(obs_shape), "pred_size": pred_size}
        )
        self.env_net = hydra.utils.instantiate(config.env_net, **params, key=env_key)
        self._flatten_features = not is_conv

        key, emb_key = jax.random.split(key)
        embedding_dim = config.sequence.embedding_dim
        # One row per assignment plus one for the epsilon marker, which the sequence builder writes
        # at index `len(assignments)`.
        self.embedding = nn.Embedding(
            num_embeddings=self.lift.num_param_assignments + 1,
            embedding_size=embedding_dim,
            key=emb_key,
        )

        key, ds_key = jax.random.split(key)
        self.deep_sets = hydra.utils.instantiate(
            config.sequence.deep_sets,
            embedding_dim=embedding_dim,
            key=ds_key,
        )
        key, gru_key = jax.random.split(key)
        self.gru = GRUCell(
            input_size=2 * config.sequence.deep_sets.out_size,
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
        masked_flat = jax.vmap(self._compute_masked_flat_params)(obs.goal.seq, params)
        features = (
            self._flatten_features_fn(obs.features)
            if self._flatten_features
            else obs.features
        )
        x = jax.vmap(lambda f, p: self.env_net(f, masked_goal_params=p))(
            features, masked_flat
        )
        emb = jax.vmap(self._compute_sequence_embedding)(obs.goal.seq)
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

    def _compute_sequence_embedding(self, seq: JaxGraphReachAvoidSequence) -> jax.Array:
        def embed_assignment_set(indices: jax.Array) -> jax.Array:
            mask = indices != -1
            safe_indices = jnp.maximum(indices, 0)
            rows = self.lift.param_assignment_rows(safe_indices)
            embeddings = self._lookup(self.embedding, rows) * mask[:, None]
            return self.deep_sets(embeddings)

        reach_emb = jax.vmap(embed_assignment_set)(seq.reach)
        avoid_emb = jax.vmap(embed_assignment_set)(seq.avoid)
        reach_avoid = jnp.concatenate([reach_emb, avoid_emb], axis=-1)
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

    def _lookup(self, embedding: nn.Embedding, indices: jax.Array) -> jax.Array:
        if self.deterministic:
            return deterministic_lookup(embedding.weight, indices)
        return embedding.weight[indices]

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
