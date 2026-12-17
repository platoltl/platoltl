"""A `placeholder` model must load over a *smaller* alphabet than it trained on, and refuse a larger.

Eval sizes its alphabet from its own formula set, so a `naive`/`siams` baseline routinely meets an
alphabet it was not built for. Its proposition table and the dense goal block it feeds `env_net`
are both count-sized, so the model is rebuilt at training width and fed the narrower alphabet
through an `AlphabetLift`. What that has to produce is a parameter tree identical to the training
one -- measured here by building the same backbone twice and comparing every leaf, because a lift
that quietly sized one leaf to the eval alphabet would still run and would still fail to load.

The mapping itself is measured over a two-predicate alphabet. Shrinking a single-predicate one
leaves every index where it was, so it would pass a lift that did nothing at all.

A `pred_inst` model has no count-sized leaf and so admits any alphabet, wider included. That
refusal must therefore key off the embedding mode, which is measured here too.
"""

import functools

import equinox as eqx
import jax
import jax.numpy as jnp
import pytest
from hydra import compose, initialize
from hydra.utils import instantiate

from platoltl.alg.common.model.alphabet_lift import AlphabetLift
from platoltl.environments.predicates import Alphabet
from platoltl.utils.hydra_utils import make_env

#: The one environment shipping all four backbones, so the shape comparison runs over one alphabet.
MODEL_EXPERIMENT = "rgb_zone_env"
BACKBONES = ["ltl_gnn", "ltl2action", "struct_ltl", "deep_ltl"]

#: The backbones offering a per-instance proposition embedding. `deep_ltl` is placeholder-only.
PORTABLE_BACKBONES = ["ltl_gnn", "ltl2action", "struct_ltl"]

TRAINED_AT = 4
EVAL_AT = 2

#: Two predicates, so a shrunk `xy` block starts at a different row than it did at training width.
MAPPING_EXPERIMENT = "rgb_xy_warehouse_env"
MAPPING_WIDE = {"has": 4, "xy": 4}
MAPPING_NARROW = {"has": 2, "xy": 2}


@functools.cache
def _alphabet(
    experiment: str, overrides: tuple[str, ...]
) -> tuple[Alphabet, object, object]:
    with initialize(version_base="1.1", config_path="../../../../conf"):
        cfg = compose(
            config_name="train", overrides=[f"experiment={experiment}", *overrides]
        )
    env, env_params = make_env(cfg)
    return env.alphabet, env, (cfg, env_params)


def _build(backbone: str, count: int, param_count: int | None, prop_emb: str = "naive"):
    """The backbone for `count` propositions, with parameters sized for `param_count`.

    Built abstractly: array leaves are `jax.ShapeDtypeStruct`s.
    """
    alphabet, env, (cfg, env_params) = _alphabet(
        MODEL_EXPERIMENT,
        (
            f"envs/{MODEL_EXPERIMENT}/backbone={backbone}",
            f"envs/{MODEL_EXPERIMENT}/prop_emb={prop_emb}",
            f"env.alphabet_counts.at={count}",
        ),
    )
    assert alphabet.num_propositions == count, (
        "the override did not reach the alphabet, so this measures nothing"
    )
    param_alphabet = (
        None
        if param_count is None
        else Alphabet(alphabet.predicates, {"at": param_count})
    )
    return eqx.filter_eval_shape(
        lambda: instantiate(
            cfg.model.backbone,
            obs_shape=env.observation_space(env_params).shape,
            key=jax.random.PRNGKey(0),
            env_net=cfg.model.env_net,
            _partial_=True,
        )(alphabet=alphabet, param_alphabet=param_alphabet)
    )


def _is_inexact_leaf(x) -> bool:
    return isinstance(x, jax.ShapeDtypeStruct) and jnp.issubdtype(x.dtype, jnp.inexact)


def _leaf_shapes(model) -> dict[str, tuple[int, ...]]:
    leaves, _ = jax.tree_util.tree_flatten_with_path(
        eqx.filter(model, _is_inexact_leaf)
    )
    shapes = {jax.tree_util.keystr(path): leaf.shape for path, leaf in leaves}
    assert shapes, (
        "no float leaf passed the filter, so any comparison of these is vacuous"
    )
    return shapes


def _mapping_lift() -> tuple[AlphabetLift, Alphabet, Alphabet]:
    predicates = _alphabet(MAPPING_EXPERIMENT, ())[0].predicates
    wide = Alphabet(predicates, MAPPING_WIDE)
    narrow = Alphabet(predicates, MAPPING_NARROW)
    return AlphabetLift.build(narrow, wide), narrow, wide


@pytest.mark.parametrize("backbone", BACKBONES)
def test_a_lifted_model_has_the_shapes_it_trained_with(backbone: str):
    """Non-vacuous only alongside its contrast in `test_alphabet_portability.py`.

    `test_a_placeholder_model_is_pinned_to_its_count` asserts these leaves do depend on the count.
    """
    trained = _leaf_shapes(_build(backbone, TRAINED_AT, None))
    lifted = _leaf_shapes(_build(backbone, EVAL_AT, TRAINED_AT))
    differing = {
        k: (trained.get(k), lifted.get(k))
        for k in trained | lifted
        if trained.get(k) != lifted.get(k)
    }
    assert not differing, (
        f"{backbone} lifted to {TRAINED_AT} still carries {EVAL_AT}-sized leaves "
        f"{sorted(differing)}: {differing}"
    )


@pytest.mark.parametrize("backbone", PORTABLE_BACKBONES)
def test_a_count_portable_model_admits_a_wider_alphabet(backbone: str):
    """A `pred_inst` model has no count-sized leaf, so a wider eval alphabet needs no lift.

    Formula sets routinely derive more instances than training declared. Sizing the lift before the
    embedding mode is known would refuse those on a model that has nothing to lift.
    """
    eval_at, trained_at = TRAINED_AT, EVAL_AT
    lifted = _leaf_shapes(_build(backbone, eval_at, trained_at, prop_emb="plato"))
    unlifted = _leaf_shapes(_build(backbone, eval_at, None, prop_emb="plato"))
    assert lifted == unlifted, (
        f"{backbone} sized a leaf to the training alphabet it was handed, so its parameters "
        f"still depend on a proposition count: {lifted.keys() ^ unlifted.keys()}"
    )


@pytest.mark.parametrize("backbone", PORTABLE_BACKBONES)
def test_a_placeholder_model_still_refuses_a_wider_alphabet(backbone: str):
    """The guard is on the embedding mode, not on the widening check itself."""
    with pytest.raises(ValueError, match="cannot admit"):
        _build(backbone, TRAINED_AT, EVAL_AT)


def test_a_wider_eval_alphabet_is_refused():
    _, narrow, wide = _mapping_lift()
    with pytest.raises(ValueError, match=r"has needs 4 but the model holds 2"):
        AlphabetLift.build(wide, narrow)


def test_propositions_keep_their_meaning_across_the_lift():
    lift, narrow, wide = _mapping_lift()
    assert lift.prop_rows != tuple(range(narrow.num_propositions)), (
        "these counts leave every index where it was, so the mapping is untested"
    )
    for i, name in enumerate(narrow.propositions):
        assert wide.propositions[lift.prop_rows[i]] == name


def test_the_dense_goal_block_lands_on_the_rows_it_trained_on():
    lift, narrow, wide = _mapping_lift()
    dense = jnp.arange(narrow.num_propositions, dtype=jnp.float32)[:, None] + 1.0
    lifted = lift.lift_dense(dense)
    assert lifted.shape == (wide.num_propositions, 1)
    for i in range(narrow.num_propositions):
        assert lifted[lift.prop_rows[i], 0] == dense[i, 0]
    unreached = set(range(wide.num_propositions)) - set(lift.prop_rows)
    assert all(lifted[row, 0] == 0.0 for row in unreached), (
        "a row the narrower alphabet does not reach must read as absent, not as some other instance"
    )


def test_assignments_keep_their_meaning_across_the_lift():
    """The DeepLTL path indexes assignments, not propositions, and they enumerate differently.

    `_has_0_` is proposition 0 in both alphabets, but the assignment `{_has_0_, _has_1_}` sits at
    different rows in a 2-instance and a 4-instance enumeration.
    """
    lift, narrow, wide = _mapping_lift()
    rows = lift.param_assignment_rows(jnp.arange(len(narrow.assignments) + 1))
    for i, assignment in enumerate(narrow.assignments):
        assert wide.assignments[rows[i]] == assignment
    assert rows[-1] == len(wide.assignments), (
        "the epsilon marker sits one past the last assignment, so it must move with the table"
    )
