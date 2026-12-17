from math import prod
from typing import Literal, NamedTuple, cast, override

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
from platoltl.alg.struct_ltl.reach_avoid.jax_clause_reach_avoid_sequence import (
    JaxClauseReachAvoidSequence,
)
from platoltl.environments.environment import PredInstParams
from platoltl.environments.predicates import Alphabet
from platoltl.environments.spaces import Struct
from platoltl.networks.alibi_attention import ALiBiAttention
from platoltl.networks.conv_net import ConvNet
from platoltl.networks.deep_sets import DeepSets
from platoltl.networks.gru_cell import GRUCell
from platoltl.networks.mlp import MLP
from platoltl.networks.positional_attention import PositionalAttention
from platoltl.networks.utils.embedding import deterministic_lookup
from platoltl.rl.actor_critic import Backbone


class StructLTLBackbone(Backbone):
    env_net: MLP | ConvNet
    prop_embedding: nn.Embedding | None
    epsilon_embedding: jax.Array
    neg_linear: nn.Linear
    clause_mlp: DeepSets
    disjunct_mlp: DeepSets
    gru: GRUCell | None
    attention: ALiBiAttention | PositionalAttention | None
    pred_inst_embedding: ParamEmbedding | None

    feature_dim: int = eqx.field(static=True)
    _flatten_features: bool = eqx.field(static=True)
    _sequence_encoder: Literal["gru", "attention"] = eqx.field(static=True)
    prop_embedding_mode: str = eqx.field(static=True)
    requires_pred_inst_params: bool = eqx.field(static=True)
    alphabet: Alphabet = eqx.field(static=True)
    normalize_goal_params: bool = eqx.field(static=True)
    lift: AlphabetLift = eqx.field(static=True)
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
        prop_embedding_mode = self._resolve_prop_embedding_mode(config)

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

        embedding_dim = config.sequence.embedding_dim

        # The epsilon marker and the propositions are two unrelated jobs, so they are two
        # parameters. One `nn.Embedding(num_propositions + 1, E)` used to serve both, which made
        # EVERY model's parameter tree count-sized -- including `pred_inst`, where the proposition
        # rows of that table are never read at all. Split, a `pred_inst` model has no count-sized
        # leaf and so loads under whatever alphabet the formula set derives.
        key, eps_key = jax.random.split(key)
        self.epsilon_embedding = jax.random.normal(eps_key, (embedding_dim,))
        if is_placeholder:
            key, emb_key = jax.random.split(key)
            self.prop_embedding = nn.Embedding(
                num_embeddings=self.lift.num_param_propositions,
                embedding_size=embedding_dim,
                key=emb_key,
            )
        else:
            self.prop_embedding = None
        key, param_emb_key = jax.random.split(key)
        self.pred_inst_embedding = build_param_embedding(
            mode=cast(PropositionEmbeddingMode, prop_embedding_mode),
            config=config,
            alphabet=alphabet,
            prop_embedding_dim=embedding_dim,
            key=param_emb_key,
            algorithm_name="StructLTLBackbone",
            deterministic=self.deterministic,
        )

        key, neg_key = jax.random.split(key)
        self.neg_linear = nn.Linear(
            in_features=embedding_dim, out_features=embedding_dim, key=neg_key
        )
        key, clause_key = jax.random.split(key)
        self.clause_mlp = hydra.utils.instantiate(
            config.sequence.clause_mlp, embedding_dim=embedding_dim, key=clause_key
        )
        key, disjunct_key = jax.random.split(key)
        self.disjunct_mlp = hydra.utils.instantiate(
            config.sequence.disjunct_mlp, embedding_dim=embedding_dim, key=disjunct_key
        )

        self._sequence_encoder = getattr(config.sequence, "encoder", "gru")
        sequence_dim = 2 * config.sequence.disjunct_mlp.out_size

        key, encoder_key = jax.random.split(key)
        if self._sequence_encoder == "attention":
            self.gru = None
            self.attention = hydra.utils.instantiate(
                config.sequence.attention, input_dim=sequence_dim, key=encoder_key
            )
            sequence_output_dim = sequence_dim
        elif self._sequence_encoder == "gru":
            self.gru = GRUCell(
                input_size=sequence_dim,
                hidden_size=2 * embedding_dim,
                key=encoder_key,
            )
            self.attention = None
            sequence_output_dim = 2 * embedding_dim
        else:
            raise ValueError(
                f"Unknown sequence encoder type: {self._sequence_encoder}."
            )

        self.feature_dim = self.env_net.output_size + sequence_output_dim

    @property
    def num_propositions(self) -> int:
        return self.alphabet.num_propositions

    def _resolve_prop_embedding_mode(self, config: DictConfig) -> str:
        prop_embedding_mode = resolve_proposition_embedding_mode(
            config.get("prop_emb_mode"),
            supported_modes=("placeholder", "pred_inst", "shared", "discrete"),
            default_mode="placeholder",
            algorithm_name="StructLTLBackbone",
        )
        self.prop_embedding_mode = prop_embedding_mode
        self.requires_pred_inst_params = prop_embedding_mode != "placeholder"
        return prop_embedding_mode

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
        self, seq: JaxClauseReachAvoidSequence, pred_inst_params: PredInstParams
    ) -> jax.Array:
        all_prop_idx = jnp.concatenate(
            [
                seq.reach_clauses.ravel(),
                seq.avoid_clauses.ravel(),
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
        seq: JaxClauseReachAvoidSequence,
        pred_inst_params: PredInstParams | None,
    ) -> jax.Array:
        proposition_embeddings = compute_proposition_embeddings(
            mode=cast(PropositionEmbeddingMode, self.prop_embedding_mode),
            num_propositions=self.num_propositions,
            pred_inst_params=pred_inst_params,
            placeholder_embedding_fn=self._embed_placeholder_prop,
            param_embedding_fn=self._compute_pred_inst_embeddings,
        )
        # Hoist the per-literal negation out of the innermost (per-slot) loop. neg_linear is a
        # per-row affine map, so gathering commutes with it: applying it once to the
        # [num_propositions, E] bank and gathering the negated row is bit-identical to running
        # neg_linear on every (mostly-padding) literal slot, but costs ~num_propositions matmuls
        # per env instead of one per slot.
        negated_embeddings = jax.vmap(self.neg_linear)(proposition_embeddings)

        def gather(bank: jax.Array, idx: jax.Array) -> jax.Array:
            if self.deterministic:
                return deterministic_lookup(bank, idx)
            return bank[idx]

        def embed_clause(indices: jax.Array, neg_mask: jax.Array) -> jax.Array:
            # Epsilon is an OVERRIDE on top of the proposition lookup, not a row appended to the
            # bank. An epsilon literal is a jump inside the automaton, and "not-a-jump" is not
            # something a clause can demand -- so it never passes through `neg_linear`, and the
            # ordering here is what makes that true regardless of what `neg_mask` says at an
            # epsilon slot. (The sequence builder only ever writes the epsilon index into
            # `reach_clauses[..., 0]` with `reach_negatives` False, and never into `avoid_clauses`,
            # so the mask is already False there; applying epsilon last means this does not depend
            # on that.)
            mask = indices != -1
            safe_indices = jnp.maximum(indices, 0)
            prop_indices = jnp.clip(safe_indices, 0, self.num_propositions - 1)
            is_epsilon = safe_indices == self.num_propositions
            pos = gather(proposition_embeddings, prop_indices)
            neg = gather(negated_embeddings, prop_indices)
            embeddings = jnp.where(neg_mask[:, None], neg, pos)
            embeddings = jnp.where(
                is_epsilon[:, None], self.epsilon_embedding[None, :], embeddings
            )
            embeddings = embeddings * mask[:, None]
            return self.clause_mlp(embeddings)

        def embed_disjunct(
            clauses: jax.Array, neg_masks: jax.Array, num_clauses: jax.Array
        ) -> jax.Array:
            clause_embeddings = jax.vmap(embed_clause)(clauses, neg_masks)
            mask = jnp.arange(clauses.shape[0]) < num_clauses
            clause_embeddings = clause_embeddings * mask[:, None]
            return self.disjunct_mlp(clause_embeddings)

        reach_emb = jax.vmap(embed_clause)(seq.reach_clauses, seq.reach_negatives)
        avoid_emb = jax.vmap(embed_disjunct)(
            seq.avoid_clauses, seq.avoid_negatives, seq.num_avoid_clauses
        )
        reach_avoid = jnp.concatenate([reach_emb, avoid_emb], axis=-1)

        if self._sequence_encoder == "attention":
            return self._encode_with_attention(reach_avoid, seq.depth)
        else:
            return self._encode_with_gru(reach_avoid, seq.depth)

    def _lookup(self, embedding: nn.Embedding, indices: jax.Array) -> jax.Array:
        if self.deterministic:
            return deterministic_lookup(embedding.weight, indices)
        return embedding.weight[indices]

    def _embed_placeholder_prop(self, prop_idx: jax.Array) -> jax.Array:
        assert self.prop_embedding is not None
        return self._lookup(self.prop_embedding, self.lift.param_prop_rows(prop_idx))

    def _compute_pred_inst_embeddings(
        self, pred_inst_params: PredInstParams
    ) -> jax.Array:
        assert self.pred_inst_embedding is not None
        return self.pred_inst_embedding(pred_inst_params)

    def _encode_with_gru(self, reach_avoid: jax.Array, depth: jax.Array) -> jax.Array:
        assert self.gru is not None
        gru = self.gru
        h0 = jnp.zeros((gru.hidden_size,))

        def gru_step(carry, inputs):
            hidden, step = carry
            hidden = jax.lax.cond(
                step <= depth, lambda: gru(inputs, hidden), lambda: hidden
            )
            return (hidden, step - 1), None

        max_seq_length = reach_avoid.shape[0]
        (final_hidden, _), _ = jax.lax.scan(
            gru_step, (h0, max_seq_length), reach_avoid, reverse=True, unroll=8
        )
        return final_hidden

    def _encode_with_attention(
        self, reach_avoid: jax.Array, depth: jax.Array
    ) -> jax.Array:
        assert self.attention is not None
        max_seq_length = reach_avoid.shape[0]
        current_step = reach_avoid[0]
        mask = jnp.arange(max_seq_length) < depth
        return self.attention(current_step, reach_avoid, mask)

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
