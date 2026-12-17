"""Parity guard for the neg_linear negated-bank hoist in StructLTLBackbone.

`_compute_sequence_embedding` applies `neg_linear` once to the `[num_propositions, E]` proposition
bank and gathers the positive / negated row per slot, rather than per literal slot inside the
innermost clause loop. Because `neg_linear` is a per-row affine map, gathering commutes with it, so
both orders feed `clause_mlp` the same per-slot embedding.

Epsilon is an override applied after the negation choice, not a row of either bank, so a
negated slot can never gather it and an epsilon slot can never be negated -- whatever
`neg_mask` says. That is asserted here at the transform level; that the sequence builder never
asks for a negated epsilon in the first place is asserted in `test_epsilon_is_never_negated.py`.

This test reproduces both the per-slot and hoisted `embed_clause` transforms as standalone
functions parameterised by a real backbone's `neg_linear` / `clause_mlp`, and asserts they
agree to float32 tolerance on O(1)-magnitude random clauses covering positive, negated,
epsilon and padding slots.

Run at O(1) magnitude on purpose: an earlier end-to-end check compared the final sequence
embedding, whose randomly-initialised attention output is ~1e-7, so any bit difference was
swamped by cancellation noise. Comparing the clause transform directly keeps the signal O(1).
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hydra import compose, initialize
from hydra.utils import instantiate

from platoltl.networks.utils.embedding import deterministic_lookup
from platoltl.utils.hydra_utils import make_env


@pytest.fixture(scope="module")
def base_backbone():
    """The poses_env StructLTL backbone, built once; tests select the gather path on a copy."""
    with initialize(version_base="1.1", config_path="../../../conf"):
        cfg = compose(
            config_name="train",
            overrides=[
                "experiment=poses_env",
                "envs/poses_env/backbone=struct_ltl",
                "envs/poses_env/prop_emb=naive",
            ],
        )
    env, env_params = make_env(cfg)
    obs_shape = env.observation_space(env_params).shape
    return instantiate(
        cfg.model.backbone,
        obs_shape=obs_shape,
        key=jax.random.PRNGKey(0),
        env_net=cfg.model.env_net,
        _partial_=True,
    )(alphabet=env.alphabet)


def _with_gather_path(backbone, deterministic: bool):
    """`backbone` with `deterministic` forced, so both gather paths are tested."""
    return eqx.tree_at(lambda b: b.deterministic, backbone, deterministic)


def _per_slot_embed_clause(backbone, proposition_embeddings, epsilon_embedding):
    """Reference semantics: neg_linear per slot, epsilon applied last as an override."""
    num_props = backbone.num_propositions

    def embed_clause(indices, neg_mask):
        mask = indices != -1
        safe_indices = jnp.maximum(indices, 0)
        prop_indices = jnp.clip(safe_indices, 0, num_props - 1)
        is_epsilon = safe_indices == num_props
        if backbone.deterministic:
            embeddings = deterministic_lookup(proposition_embeddings, prop_indices)
        else:
            embeddings = proposition_embeddings[prop_indices]
        neg_embeddings = jax.vmap(backbone.neg_linear)(embeddings)
        embeddings = jnp.where(neg_mask[:, None], neg_embeddings, embeddings)
        embeddings = jnp.where(
            is_epsilon[:, None], epsilon_embedding[None, :], embeddings
        )
        embeddings = embeddings * mask[:, None]
        return backbone.clause_mlp(embeddings)

    return embed_clause


def _hoisted_embed_clause(backbone, proposition_embeddings, epsilon_embedding):
    """Hoisted negated-bank neg_linear (the shipped path)."""
    num_props = backbone.num_propositions
    negated_embeddings = jax.vmap(backbone.neg_linear)(proposition_embeddings)

    def gather(bank, idx):
        if backbone.deterministic:
            return deterministic_lookup(bank, idx)
        return bank[idx]

    def embed_clause(indices, neg_mask):
        mask = indices != -1
        safe_indices = jnp.maximum(indices, 0)
        prop_indices = jnp.clip(safe_indices, 0, num_props - 1)
        is_epsilon = safe_indices == num_props
        pos = gather(proposition_embeddings, prop_indices)
        neg = gather(negated_embeddings, prop_indices)
        embeddings = jnp.where(neg_mask[:, None], neg, pos)
        embeddings = jnp.where(
            is_epsilon[:, None], epsilon_embedding[None, :], embeddings
        )
        embeddings = embeddings * mask[:, None]
        return backbone.clause_mlp(embeddings)

    return embed_clause


@eqx.filter_jit
def _apply(make_embed_clause, backbone, bank, epsilon, indices, neg_masks):
    """`make_embed_clause`'s transform, vmapped over clauses and jitted once per gather path.

    The arrays are traced arguments rather than closed-over constants, so neither path is
    constant-folded.
    """
    return jax.vmap(make_embed_clause(backbone, bank, epsilon))(indices, neg_masks)


def _random_clauses(backbone):
    num_props = backbone.num_propositions
    emb_dim = backbone.neg_linear.weight.shape[-1]
    key = jax.random.PRNGKey(7)
    k_bank, k_eps, k_idx, k_neg = jax.random.split(key, 4)
    # O(1)-magnitude bank + epsilon so the comparison sits well above the float32 floor.
    proposition_embeddings = jax.random.normal(k_bank, (num_props, emb_dim))
    epsilon_embedding = jax.random.normal(k_eps, (emb_dim,))
    n_clauses, max_lit = 64, 4
    # Draw indices in [-1, num_props] so every slot type appears: -1 padding, [0,num_props)
    # props, num_props epsilon. `neg_mask` is drawn independently, so epsilon slots DO get a
    # True mask here -- an input the sequence builder never produces, and one both transforms
    # must resolve to epsilon rather than to a negated proposition.
    indices = jax.random.randint(k_idx, (n_clauses, max_lit), -1, num_props + 1).astype(
        jnp.int32
    )
    neg_masks = jax.random.bernoulli(k_neg, 0.5, (n_clauses, max_lit))
    return proposition_embeddings, epsilon_embedding, indices, neg_masks


@pytest.mark.parametrize("deterministic", [False, True])
def test_neg_linear_hoist_matches_per_slot(base_backbone, deterministic):
    backbone = _with_gather_path(base_backbone, deterministic)
    bank, epsilon, indices, neg_masks = _random_clauses(backbone)

    # Float32 tolerance, not bit-for-bit, on BOTH gather paths. The gather itself is exact, but the
    # two paths apply `neg_linear` at different matmul batch shapes -- `(num_props, E)` hoisted
    # vs `(n_clauses * max_lit, E)` per slot -- and XLA is free to contract those differently.
    np.testing.assert_allclose(
        np.asarray(
            _apply(_hoisted_embed_clause, backbone, bank, epsilon, indices, neg_masks)
        ),
        np.asarray(
            _apply(_per_slot_embed_clause, backbone, bank, epsilon, indices, neg_masks)
        ),
        rtol=1e-6,
        atol=1e-6,
    )


@pytest.mark.parametrize("deterministic", [False, True])
def test_epsilon_slot_ignores_the_negation_mask(base_backbone, deterministic):
    """An epsilon slot embeds as epsilon whether or not its `neg_mask` bit is set.

    `neg_linear` is what a clause applies to say "this literal is negated". Epsilon is a jump
    inside the automaton, so there is nothing to negate, and the transform must not depend on a
    mask bit that the sequence builder never sets.
    """
    backbone = _with_gather_path(base_backbone, deterministic)
    bank, epsilon, indices, neg_masks = _random_clauses(backbone)

    is_epsilon = indices == backbone.num_propositions
    assert bool(np.any(np.asarray(is_epsilon & neg_masks))), (
        "the draw produced no negated epsilon slot, so this asserts nothing"
    )
    cleared = jnp.where(is_epsilon, False, neg_masks)

    np.testing.assert_array_equal(
        np.asarray(
            _apply(_hoisted_embed_clause, backbone, bank, epsilon, indices, neg_masks)
        ),
        np.asarray(
            _apply(_hoisted_embed_clause, backbone, bank, epsilon, indices, cleared)
        ),
    )
