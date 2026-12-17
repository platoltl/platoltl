"""Tests for `PredInstEmbedding` — one MLP per predicate type, routed by the alphabet.

The invariant under test: routing is not computed anywhere. Parameters arrive predicate-keyed and
propositions are laid out predicate-block-contiguously, so each net sees its own block and its own
predicate's arguments. FalloutWorld is the case that discriminates: its declaration order (`rad`
first, then `loc`) differs from alphabetical, so an implementation that sorts param-group names
loses the radiation threshold and every location's y coordinate. What is asserted is that every
declared argument reaches its net.
"""

import jax
import jax.numpy as jnp
import pytest
from hydra import compose, initialize
from omegaconf import DictConfig

from platoltl.alg.common.model.pred_inst_embedding import (
    PredInstEmbedding,
    build_pred_inst_embedding,
)
from platoltl.environments.predicates import Alphabet, Domain, PredicateSpec
from platoltl.utils.hydra_utils import make_env
from test.conftest import make_shipped_env

_KEY = jax.random.PRNGKey(0)
_EMB_DIM = 6

_RGB = Domain("rgb", dim=3, low=0.0, high=1.0, tol=0.1, margin=0.0, keepout=0.3)
_XY = Domain("xy", dim=2, low=-1.0, high=1.0, tol=0.2, margin=0.0, keepout=0.5)

_WAREHOUSE = Alphabet(
    [PredicateSpec("has", (_RGB,), cap=1), PredicateSpec("xy", (_XY,), cap=1)],
    {"has": 2, "xy": 2},
)


def _make_embedding(alphabet: Alphabet, hidden_sizes=(8,)) -> PredInstEmbedding:
    return PredInstEmbedding(
        alphabet=alphabet,
        prop_embedding_dim=_EMB_DIM,
        hidden_sizes=list(hidden_sizes),
        key=_KEY,
    )


def _params(alphabet: Alphabet, **blocks) -> tuple:
    """Build a parameter container, defaulting any unnamed predicate's block to zeros."""
    full = {}
    for pred, n in zip(alphabet.predicates, alphabet.counts, strict=True):
        given = blocks.get(pred.name)
        full[pred.name] = {
            slot: (
                jnp.asarray(given[slot], dtype=jnp.float32)
                if given is not None and slot in given
                else jnp.zeros((n, domain.dim), dtype=jnp.float32)
            )
            for slot, domain in zip(pred.slot_names, pred.args, strict=True)
        }
    return alphabet.build_params(**full)


# ------------------------------------------------------------------- one net per predicate


def test_net_input_width_is_the_predicates_own_args() -> None:
    """Each net consumes its predicate's arguments and nothing else.

    Not the padded `total_param_dim` row: that width depends on what the *other* predicates
    declare, so `has`'s net would be fed a block of structural zeros sized by `xy`.
    """
    embedding = _make_embedding(_WAREHOUSE)
    widths = [net.layers[0].weight.shape[1] for net in embedding.nets]
    assert widths == [_RGB.dim, _XY.dim]


def test_predicate_with_no_instances_keeps_its_net() -> None:
    """A count-0 predicate is admitted, and its (never-called) net still exists.

    One net per predicate TYPE keeps the parameter tree independent of the counts, which is what
    lets a checkpoint load across alphabets: eval sizes its alphabet from its own formula set, and
    a set that never names a predicate derives 0 for it (8 of the shipped xyz_rpy sets do).
    Dropping the absent predicate's net would put the counts back into the tree.
    """
    alphabet = Alphabet(
        [PredicateSpec("has", (_RGB,), cap=1), PredicateSpec("xy", (_XY,), cap=1)],
        {"has": 2, "xy": 0},
    )
    embedding = _make_embedding(alphabet)
    assert len(embedding.nets) == len(alphabet.predicates)
    # Same tree structure as the full-count alphabet: identical shapes, leaf for leaf.
    full = jax.tree.map(lambda x: x.shape, jax.tree.leaves(_make_embedding(_WAREHOUSE)))
    assert jax.tree.map(lambda x: x.shape, jax.tree.leaves(embedding)) == full
    # And it forwards, emitting only the propositions the alphabet actually has.
    assert embedding(_params(alphabet)).shape == (2, _EMB_DIM)


def test_an_alphabet_with_no_propositions_at_all_is_rejected() -> None:
    """Count 0 everywhere is not a small alphabet, it is an empty one -- nothing to embed."""
    alphabet = Alphabet(
        [PredicateSpec("has", (_RGB,), cap=1), PredicateSpec("xy", (_XY,), cap=1)],
        {"has": 0, "xy": 0},
    )
    with pytest.raises(ValueError, match="no propositions"):
        _make_embedding(alphabet)


# --------------------------------------------------------------------------- forward pass


def test_rows_follow_the_alphabets_proposition_order() -> None:
    out = _make_embedding(_WAREHOUSE)(_params(_WAREHOUSE))
    assert out.shape == (_WAREHOUSE.num_propositions, _EMB_DIM)


def test_slot_embedding_depends_only_on_its_own_params() -> None:
    embedding = _make_embedding(_WAREHOUSE)
    has = jnp.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]])
    xy = jnp.array([[0.7, 0.8], [0.9, 1.0]])
    base = embedding(_params(_WAREHOUSE, has={"rgb_0": has}, xy={"xy_0": xy}))

    for block, key, rows in (("has", "rgb_0", has), ("xy", "xy_0", xy)):
        for i in range(rows.shape[0]):
            blocks = {"has": {"rgb_0": has}, "xy": {"xy_0": xy}}
            blocks[block] = {key: rows.at[i].add(0.25)}
            moved = embedding(_params(_WAREHOUSE, **blocks))
            # `has` occupies rows 0..1, `xy` rows 2..3, in declaration order.
            perturbed = i if block == "has" else 2 + i
            for slot in range(_WAREHOUSE.num_propositions):
                if slot == perturbed:
                    assert not jnp.allclose(moved[slot], base[slot])
                else:
                    assert jnp.array_equal(moved[slot], base[slot])


def test_same_predicate_shares_a_net_and_different_predicates_do_not() -> None:
    embedding = _make_embedding(_WAREHOUSE)
    out = embedding(
        _params(
            _WAREHOUSE,
            has={"rgb_0": jnp.tile(jnp.array([0.3, 0.4, 0.5]), (2, 1))},
            xy={"xy_0": jnp.tile(jnp.array([0.3, 0.4]), (2, 1))},
        )
    )
    assert jnp.array_equal(out[0], out[1])  # both `has`
    assert jnp.array_equal(out[2], out[3])  # both `xy`
    assert not jnp.allclose(out[0], out[2])  # different predicates, different nets


# ------------------------------------------------------ FalloutWorld coverage


def test_fallout_embedding_sees_the_threshold_and_both_location_coords() -> None:
    """Every parameter column reaches the embedding: `rad`'s threshold and both `loc` coords."""
    env, _ = make_shipped_env("FalloutWorld")
    alphabet = env.alphabet
    embedding = _make_embedding(alphabet)

    # Built from the shipped alphabet, not a hard-coded row count: the `loc` count is a task knob
    # (it has moved 3 -> 8), and a literal here would be that count derived a second time.
    num_loc = alphabet.count("loc")
    rad = jnp.array([[0.5]])
    loc = jnp.stack(
        [jnp.arange(num_loc) * 0.2, jnp.arange(num_loc) * 0.2 + 0.1], axis=-1
    )
    build = lambda r, ll: _params(alphabet, rad={"thr_0": r}, loc={"coord_0": ll})
    base = embedding(build(rad, loc))

    # The radiation threshold must move the `_rad_` embedding.
    assert not jnp.allclose(embedding(build(rad.at[0, 0].set(0.9), loc))[0], base[0])

    # Each location's x AND y must move that location's embedding.
    rad_block = alphabet.prop_slice("rad").stop
    for i in range(num_loc):
        for col in range(2):
            moved = embedding(build(rad, loc.at[i, col].add(0.3)))
            slot = rad_block + i
            assert not jnp.allclose(moved[slot], base[slot]), (
                f"location {i} is blind to argument column {col}"
            )


# ------------------------------------------------------------------- config builder


@pytest.mark.parametrize(
    "env_dir",
    [
        "fallout_world",
        "rgb_xy_warehouse_env",
        "poses_env",
        "rgb_zone_env",
    ],
)
def test_every_env_plato_config_builds_over_its_alphabet(env_dir: str) -> None:
    """`prop_emb/plato.yaml` is now alphabet-agnostic: it must build for every env unchanged."""
    with initialize(version_base="1.1", config_path="../../../../conf"):
        cfg = compose(
            config_name="train",
            overrides=[f"experiment={env_dir}", f"envs/{env_dir}/prop_emb=plato"],
        )
    env, _ = make_env(cfg)

    embedding = build_pred_inst_embedding(
        config=cfg.model.backbone,
        alphabet=env.alphabet,
        prop_embedding_dim=_EMB_DIM,
        key=_KEY,
        algorithm_name="test",
    )
    assert len(embedding.nets) == len(env.alphabet.predicates)

    out = embedding(_params(env.alphabet))
    assert out.shape == (env.alphabet.num_propositions, _EMB_DIM)


def test_missing_net_hidden_sizes_fails_loudly() -> None:
    with pytest.raises(ValueError, match="net.hidden_sizes"):
        build_pred_inst_embedding(
            config=DictConfig({"pred_inst": {"net": {}}}),
            alphabet=_WAREHOUSE,
            prop_embedding_dim=_EMB_DIM,
            key=_KEY,
            algorithm_name="test",
        )


def test_missing_pred_inst_block_fails_loudly() -> None:
    with pytest.raises(ValueError, match="model.backbone.pred_inst"):
        build_pred_inst_embedding(
            config=DictConfig({}),
            alphabet=_WAREHOUSE,
            prop_embedding_dim=_EMB_DIM,
            key=_KEY,
            algorithm_name="test",
        )
