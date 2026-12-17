"""Tests for `SharedPredInstEmbedding` -- one MLP over ``[predicate embedding; padded args]``.

The fold test is the one that carries the baseline's meaning: per predicate, the shared net equals
a `PredInstEmbedding` net whose first-layer bias absorbs the predicate embedding and whose weights
are the shared weights' argument columns. The baseline is therefore Plato with every layer tied
across predicates except one bias vector.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import pytest
from hydra import compose, initialize
from omegaconf import DictConfig

from platoltl.alg.common.model.pred_inst_embedding import PredInstEmbedding
from platoltl.alg.common.model.shared_pred_inst_embedding import (
    SharedPredInstEmbedding,
    build_shared_pred_inst_embedding,
)
from platoltl.environments.predicates import Alphabet, Domain, PredicateSpec
from platoltl.utils.hydra_utils import make_env

_KEY = jax.random.PRNGKey(0)
_EMB_DIM = 6
_PRED_DIM = 4

_RGB = Domain("rgb", dim=3, low=0.0, high=1.0, tol=0.1, margin=0.0, keepout=0.3)
_XY = Domain("xy", dim=2, low=-1.0, high=1.0, tol=0.2, margin=0.0, keepout=0.5)

# Mixed argument widths (3 and 2), so `xy` rows are padded.
_WAREHOUSE = Alphabet(
    [PredicateSpec("has", (_RGB,), cap=1), PredicateSpec("xy", (_XY,), cap=1)],
    {"has": 2, "xy": 2},
)


def _make(alphabet: Alphabet, hidden_sizes=(8,)) -> SharedPredInstEmbedding:
    return SharedPredInstEmbedding(
        alphabet=alphabet,
        prop_embedding_dim=_EMB_DIM,
        pred_embedding_dim=_PRED_DIM,
        hidden_sizes=list(hidden_sizes),
        key=_KEY,
    )


def _random_params(alphabet: Alphabet, key: jax.Array) -> tuple:
    full = {}
    for pred, n in zip(alphabet.predicates, alphabet.counts, strict=True):
        full[pred.name] = {}
        for slot, domain in zip(pred.slot_names, pred.args, strict=True):
            key, k = jax.random.split(key)
            full[pred.name][slot] = jax.random.uniform(k, (n, domain.dim))
    return alphabet.build_params(**full)


def test_one_net_whose_input_is_pred_embedding_plus_widest_args() -> None:
    embedding = _make(_WAREHOUSE)
    assert embedding.net.layers[0].weight.shape[1] == _PRED_DIM + _RGB.dim
    assert embedding.pred_embedding.shape == (len(_WAREHOUSE.predicates), _PRED_DIM)


def test_shared_net_folds_into_a_plato_net_per_predicate() -> None:
    """Each predicate's output equals a Plato net built from the shared weights.

    Folding: first-layer weight = the shared weight's columns for that predicate's arguments (the
    leading ``width_p`` columns after the embedding), first-layer bias = shared bias + W_e @ e_p,
    later layers copied. A padding bug or an argument written to the wrong columns breaks it.
    """
    shared = _make(_WAREHOUSE, hidden_sizes=(8, 8))
    w0, b0 = shared.net.layers[0].weight, shared.net.layers[0].bias

    plato = PredInstEmbedding(
        alphabet=_WAREHOUSE, prop_embedding_dim=_EMB_DIM, hidden_sizes=[8, 8], key=_KEY
    )
    nets = []
    for p, (pred, net) in enumerate(
        zip(_WAREHOUSE.predicates, plato.nets, strict=True)
    ):
        width = sum(d.dim for d in pred.args)
        first = eqx.tree_at(
            lambda layer: (layer.weight, layer.bias),
            net.layers[0],
            (
                w0[:, _PRED_DIM : _PRED_DIM + width],
                b0 + w0[:, :_PRED_DIM] @ shared.pred_embedding[p],
            ),
        )
        nets.append(
            eqx.tree_at(lambda m: m.layers, net, (first, *shared.net.layers[1:]))
        )
    plato = eqx.tree_at(lambda m: m.nets, plato, tuple(nets))

    params = _random_params(_WAREHOUSE, jax.random.PRNGKey(1))
    assert jnp.allclose(shared(params), plato(params), atol=1e-5)


def test_predicate_identity_separates_identical_args() -> None:
    """Two predicates with equal (padded) arguments differ only through their embeddings."""
    rgb = Domain("rgb", dim=2, low=0.0, high=1.0, tol=0.1, margin=0.0, keepout=0.3)
    alphabet = Alphabet(
        [PredicateSpec("a", (rgb,), cap=1), PredicateSpec("b", (_XY,), cap=1)],
        {"a": 1, "b": 1},
    )
    v = jnp.array([[0.3, 0.4]])
    out = _make(alphabet)(alphabet.build_params(a={"rgb_0": v}, b={"xy_0": v}))
    assert not jnp.allclose(out[0], out[1])


def test_rows_depend_only_on_their_own_params() -> None:
    embedding = _make(_WAREHOUSE)
    has = jnp.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]])
    xy = jnp.array([[0.7, 0.8], [0.9, 1.0]])
    base = embedding(_WAREHOUSE.build_params(has={"rgb_0": has}, xy={"xy_0": xy}))
    moved = embedding(
        _WAREHOUSE.build_params(has={"rgb_0": has}, xy={"xy_0": xy.at[1].add(0.25)})
    )
    # `has` rows 0..1, `xy` rows 2..3.
    assert jnp.array_equal(moved[:3], base[:3])
    assert not jnp.allclose(moved[3], base[3])


def test_parameter_tree_is_independent_of_counts() -> None:
    sparse = Alphabet(
        [PredicateSpec("has", (_RGB,), cap=1), PredicateSpec("xy", (_XY,), cap=1)],
        {"has": 2, "xy": 0},
    )
    shapes = lambda m: [x.shape for x in jax.tree.leaves(m)]
    assert shapes(_make(sparse)) == shapes(_make(_WAREHOUSE))
    assert _make(sparse)(_random_params(sparse, _KEY)).shape == (2, _EMB_DIM)


@pytest.mark.parametrize("env_dir", ["franka_cubes_env", "fallout_world"])
def test_shipped_shared_config_builds_over_its_alphabet(env_dir: str) -> None:
    with initialize(version_base="1.1", config_path="../../../../conf"):
        cfg = compose(
            config_name="train",
            overrides=[
                f"experiment={env_dir}",
                f"envs/{env_dir}/prop_emb=shared",
                *(["env.mjx_impl=jax"] if env_dir == "franka_cubes_env" else []),
            ],
        )
    env, _ = make_env(cfg)
    embedding = build_shared_pred_inst_embedding(
        config=cfg.model.backbone,
        alphabet=env.alphabet,
        prop_embedding_dim=_EMB_DIM,
        key=_KEY,
        algorithm_name="test",
    )
    out = embedding(_random_params(env.alphabet, _KEY))
    assert out.shape == (env.alphabet.num_propositions, _EMB_DIM)


def test_missing_config_fields_fail_loudly() -> None:
    with pytest.raises(ValueError, match=r"model\.backbone\.shared`"):
        build_shared_pred_inst_embedding(
            config=DictConfig({}),
            alphabet=_WAREHOUSE,
            prop_embedding_dim=_EMB_DIM,
            key=_KEY,
            algorithm_name="test",
        )
    with pytest.raises(ValueError, match="pred_embedding_dim"):
        build_shared_pred_inst_embedding(
            config=DictConfig({"shared": {"hidden_sizes": [8]}}),
            alphabet=_WAREHOUSE,
            prop_embedding_dim=_EMB_DIM,
            key=_KEY,
            algorithm_name="test",
        )
