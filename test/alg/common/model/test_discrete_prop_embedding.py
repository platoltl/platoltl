"""Tests for `DiscretePropEmbedding` — parameters bin to a learned row, one table per predicate.

Two invariants nothing else reaches. Binning goes through the argument's own `Domain.distance`, so
a rotation just inside the `+pi` seam takes the row of a centre just inside `-pi` rather than the
Euclidean answer halfway between the two. And a predicate's arguments combine mixed-radix in
argument order, which no shipped environment exercises — all seven declare unary predicates only,
so the synthetic alphabets here are the only place a radix can be wrong and still be seen.
"""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hydra import compose, initialize
from omegaconf import DictConfig

from platoltl.alg.common.model.discrete_prop_embedding import (
    MAX_BINS_PER_PREDICATE,
    DiscretePropEmbedding,
    build_discrete_prop_embedding,
)
from platoltl.environments.predicates import Alphabet, Domain, Metric, PredicateSpec
from platoltl.utils.hydra_utils import make_env

_KEY = jax.random.PRNGKey(0)
_EMB_DIM = 5

_LINE = Domain("line", dim=1, low=0.0, high=10.0, tol=0.1, margin=0.0, keepout=0.5)
_SHORT = Domain("short", dim=1, low=0.0, high=1.0, tol=0.01, margin=0.0, keepout=0.1)
_ROT = Domain(
    "rot",
    dim=3,
    low=-math.pi,
    high=math.pi,
    tol=0.1,
    margin=0.0,
    keepout=0.5,
    metric=Metric.SO3_GEODESIC,
)

_LINE_BINS = ((0.0,), (5.0,), (10.0,))
_SHORT_BINS = ((0.0,), (1.0,))

_LINE_ALPHABET = Alphabet([PredicateSpec("p", (_LINE,), cap=1)], {"p": 3})
_ROT_ALPHABET = Alphabet([PredicateSpec("r", (_ROT,), cap=1)], {"r": 1})
_PAIR_ALPHABET = Alphabet([PredicateSpec("pair", (_LINE, _SHORT), cap=1)], {"pair": 4})


def _fixed(*rows: tuple[float, ...]) -> list:
    """A one-stage generator pipeline producing exactly ``rows`` as the domain's bin centres."""
    return [lambda _domain, _values: np.asarray(rows, dtype=np.float64)]


def _embedding(alphabet: Alphabet, bins: dict) -> DiscretePropEmbedding:
    return DiscretePropEmbedding(
        bins=alphabet.with_datasets(bins),
        prop_embedding_dim=_EMB_DIM,
        key=_KEY,
    )


def _params(alphabet: Alphabet, **blocks) -> tuple:
    """Build a parameter container, defaulting any unnamed slot to zeros."""
    full = {}
    for pred, n in zip(alphabet.predicates, alphabet.counts, strict=True):
        given = blocks.get(pred.name, {})
        full[pred.name] = {
            slot: (
                jnp.asarray(given[slot], dtype=jnp.float32)
                if slot in given
                else jnp.zeros((n, domain.dim), dtype=jnp.float32)
            )
            for slot, domain in zip(pred.slot_names, pred.args, strict=True)
        }
    return alphabet.build_params(**full)


# ------------------------------------------------------------------------- nearest centre


def test_a_value_takes_the_nearest_centres_row() -> None:
    embedding = _embedding(_LINE_ALPHABET, {"line": _fixed(*_LINE_BINS)})
    out = embedding(_params(_LINE_ALPHABET, p={"line_0": [[1.2], [7.9], [2.5]]}))
    table = embedding.tables[0].weight

    assert jnp.array_equal(out[0], table[0])  # 1.2 -> 0.0
    assert jnp.array_equal(out[1], table[2])  # 7.9 -> 10.0
    # 2.5 sits exactly between 0.0 and 5.0; the tie goes to the lower row.
    assert jnp.array_equal(out[2], table[0])


def test_a_rotation_bins_by_geodesic_angle_across_the_seam() -> None:
    """The reason binning goes through `Domain.distance` rather than a shared Euclidean argmin."""
    embedding = _embedding(
        _ROT_ALPHABET, {"rot": _fixed((0.0, 0.0, 0.0), (-math.pi + 0.05, 0.0, 0.0))}
    )
    out = embedding(_params(_ROT_ALPHABET, r={"rot_0": [[math.pi - 0.05, 0.0, 0.0]]}))
    # 0.1 rad from the seam centre against pi - 0.05 from the origin one. As plain numbers the two
    # roll values are nearly 2 * pi apart, so a Euclidean argmin answers row 0.
    assert jnp.array_equal(out[0], embedding.tables[0].weight[1])


def test_a_multi_argument_predicate_combines_its_arguments_mixed_radix() -> None:
    embedding = _embedding(
        _PAIR_ALPHABET,
        {"line": _fixed(*_LINE_BINS), "short": _fixed(*_SHORT_BINS)},
    )
    table = embedding.tables[0].weight
    assert table.shape == (len(_LINE_BINS) * len(_SHORT_BINS), _EMB_DIM)

    out = embedding(
        _params(
            _PAIR_ALPHABET,
            pair={
                "line_0": [[0.1], [0.1], [9.8], [4.9]],
                "short_0": [[0.05], [0.95], [0.05], [0.95]],
            },
        )
    )
    # Argument order is (line, short), so `line` is the major axis of the product space.
    for instance, (i, j) in enumerate([(0, 0), (0, 1), (2, 0), (1, 1)]):
        assert jnp.array_equal(out[instance], table[i * len(_SHORT_BINS) + j])


# ------------------------------------------------------------------------- declaration errors


def test_a_predicate_over_the_bin_limit_fails_loudly() -> None:
    """Two modest per-axis counts multiply past the limit — which is what the guard is for."""
    n = 65
    centres = [(float(v),) for v in np.linspace(0.0, 10.0, n)]
    alphabet = Alphabet([PredicateSpec("pair", (_LINE, _LINE), cap=1)], {"pair": 1})
    with pytest.raises(ValueError, match=f"over the limit of {MAX_BINS_PER_PREDICATE}"):
        _embedding(alphabet, {"line": _fixed(*centres)})


def test_a_domain_with_no_bins_fails_loudly() -> None:
    with pytest.raises(ValueError, match="need bin centres for every domain"):
        _embedding(_LINE_ALPHABET, {"line": None})


def test_missing_discrete_block_fails_loudly() -> None:
    with pytest.raises(ValueError, match=r"model\.backbone\.discrete"):
        build_discrete_prop_embedding(
            config=DictConfig({}),
            alphabet=_LINE_ALPHABET,
            prop_embedding_dim=_EMB_DIM,
            key=_KEY,
            algorithm_name="test",
        )


def test_missing_bins_fails_loudly() -> None:
    with pytest.raises(ValueError, match=r"model\.backbone\.discrete\.bins"):
        build_discrete_prop_embedding(
            config=DictConfig({"discrete": {}}),
            alphabet=_LINE_ALPHABET,
            prop_embedding_dim=_EMB_DIM,
            key=_KEY,
            algorithm_name="test",
        )


# ------------------------------------------------------------------------------ config builder


def test_the_shipped_discrete_config_builds_its_bins() -> None:
    """`poses_env` is the discriminating config: two domains, and the one whose bins are not a
    `Grid`. Backbone configs are `_recursive_: false`, so the generators arrive as raw config nodes
    and the builder must instantiate them itself.
    """
    with initialize(version_base="1.1", config_path="../../../../conf"):
        cfg = compose(
            config_name="train",
            overrides=[
                "experiment=poses_env",
                "envs/poses_env/prop_emb=discrete",
            ],
        )
    env, _ = make_env(cfg)

    embedding = build_discrete_prop_embedding(
        config=cfg.model.backbone,
        alphabet=env.alphabet,
        prop_embedding_dim=_EMB_DIM,
        key=_KEY,
        algorithm_name="test",
    )
    assert len(embedding.tables) == len(env.alphabet.predicates)
    out = embedding(_params(env.alphabet))
    assert out.shape == (env.alphabet.num_propositions, _EMB_DIM)
