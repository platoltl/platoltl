"""Tests for automatic graph node/edge buffer sizing.

The property that matters is that a curriculum sized by ``reach_avoid_buffer_sizes`` /
``reach_stay_buffer_sizes`` never overflows the buffers at sampling time, so these tests
drive the real sampler rather than re-deriving the arithmetic.
"""

from functools import cache

import jax
import pytest

from platoltl.alg.common.reach_avoid.utils.graph_size import compute_graph_size
from platoltl.alg.common.samplers.boolean_graph_samplers import (
    GraphBooleanReachAvoidSampler,
    GraphBooleanReachStaySampler,
    reach_avoid_buffer_sizes,
    reach_stay_buffer_sizes,
)
from platoltl.alg.common.samplers.boolean_reach_avoid_base import OrderedVisitCoupling
from platoltl.alg.common.samplers.utils.formula_cache import FormulaCache
from platoltl.alg.common.samplers.utils.graph_sizing import (
    combine_side_sizes,
    sequence_buffer_size,
)
from platoltl.environments.predicates import Alphabet, PredicateSpec
from platoltl.ltl.logic.boolean_parser import (
    MultiAndNode,
    MultiOrNode,
    NotNode,
    VarNode,
)
from test.conftest import make_shipped_env

_MAX_LENGTH = 3
_NUM_SAMPLES = 64

# Per-env vocabulary width. Sampling cost scales with the vocabulary, and the warehouse's
# 8 propositions blow up at disj_pure_length=3, so it is capped at 2 here — the sizing
# property under test is independent of how wide the vocabulary happens to be.
_DISJ_LENGTH = {"RGBZoneEnv": 3, "RGBXYWarehouseEnv": 2}


@cache
def _env_vocab(env_name):
    env, _ = make_shipped_env(env_name)
    formulas = FormulaCache(
        env.propositions,
        env.assignments,
        conj_length=3,
        disj_pure_length=_DISJ_LENGTH[env_name],
    )
    groups = [
        formulas.props,
        *formulas.ands,
        *formulas.and_nots,
        formulas.nots,
        formulas.disj_pure,
        formulas.disj_mixed,
    ]
    return env, tuple(tuple(g) for g in groups if g)


def _sample_many(sampler, num_samples=_NUM_SAMPLES):
    keys = jax.random.split(jax.random.key(0), num_samples)
    return [sampler.sample(k) for k in keys]


def test_compute_graph_size_matches_the_graph_actually_built():
    """Sharing is by object identity, not by value — the same rule ``_convert_to_arrays``
    uses, so the count is of the graph the sequence really stores."""
    a, b = VarNode("a"), VarNode("b")
    assert compute_graph_size(a) == (1, 0)
    assert compute_graph_size(NotNode(a)) == (2, 1)

    # One shared MultiAndNode object under an Or: the subtree is stored once, but the
    # single edge from the Or to it is still counted.
    conj = MultiAndNode([a, NotNode(b)])
    assert compute_graph_size(conj) == (4, 3)
    assert compute_graph_size(MultiOrNode([conj, conj])) == (5, 5)

    # Two structurally identical but separately constructed conjuncts are NOT shared.
    dup = MultiOrNode([MultiAndNode([a, NotNode(b)]), MultiAndNode([a, NotNode(b)])])
    assert compute_graph_size(dup) == (7, 8)


def test_none_and_padding_graphs_cost_one_node():
    assert compute_graph_size(None) == (1, 0)


def test_reach_and_avoid_are_sized_as_separate_sides():
    """Reach and avoid get their own buffer, so a wide avoid must not inflate the reach
    budget as if every step were widest on both sides at once."""
    atomic = [VarNode("a"), VarNode("b")]
    wide = [MultiOrNode([VarNode("a"), VarNode("b"), VarNode("c")])]  # 4 nodes, 3 edges

    narrow_reach = reach_avoid_buffer_sizes(
        atomic, wide, max_length=2, max_depth=2
    )  # avoid side dominates: 2 * (4, 3)
    assert narrow_reach == (8, 6)
    # Pooling the two vocabularies would give the same answer here, but sizing the reach
    # side alone must not see the avoid's width at all.
    assert sequence_buffer_size([[atomic]] * 2, max_length=2) == (2, 1)


def test_reach_stay_sides_have_different_shapes():
    """The reach side is EPSILON + single props; the avoid side is the vocabulary then
    the reach's complement. Sizing them together as one worst case over-counts."""
    # A two-proposition alphabet whose cap admits both at once, so the universe is all
    # four subsets and the complement of a bare prop is the other one.
    alphabet = Alphabet([PredicateSpec("a", (), cap=2)], {"a": 2})
    a, b = (VarNode(p) for p in alphabet.propositions)
    props = [a, b]
    disj = [MultiOrNode([a, b])]  # 3 nodes, 2 edges
    # reach side:  EPSILON(1) + a(1) + a(1)          = 3 nodes, 0 edges
    # avoid side:  (a|b)(3)   + ¬a(2) + ¬a(2)        = 7 nodes, 4 edges
    assert reach_stay_buffer_sizes(props, disj, max_length=3, alphabet=alphabet) == (
        7,
        4,
    )


@pytest.mark.parametrize("max_depth", [1, 2, 3])
@pytest.mark.parametrize(
    "env_name",
    ["RGBZoneEnv", pytest.param("RGBXYWarehouseEnv", marks=pytest.mark.slow)],
)
def test_sampled_sequences_fit_computed_buffers(env_name, max_depth):
    """The headline property: nothing a sampler emits overflows the computed sizes."""
    env, vocab = _env_vocab(env_name)
    flat = [f for g in vocab for f in g]
    max_nodes, max_edges = reach_avoid_buffer_sizes(
        flat, flat, max_length=_MAX_LENGTH, max_depth=max_depth
    )
    sampler = GraphBooleanReachAvoidSampler(
        depth=(1, max_depth),
        reach_formulas=flat,
        avoid_formulas=flat,
        avoid_prob=1.0,
        alphabet=env.alphabet,
        max_length=_MAX_LENGTH,
        max_nodes=max_nodes,
        max_edges=max_edges,
    )
    goals = _sample_many(sampler)
    assert len(goals) == _NUM_SAMPLES
    # Buffers really are the flat per-sequence totals.
    assert goals[0].seq.reach_graphs.nodes["type_idx"].shape[-1] == max_nodes


def test_reach_stay_sequences_fit_computed_buffers():
    """Reach-stay carries ¬reach on its stay steps, which is wider than anything in the
    vocabulary, and uses every step of the sequence — so it must be sized for both."""
    env, vocab = _env_vocab("RGBZoneEnv")
    flat = [f for g in vocab for f in g]
    max_nodes, max_edges = reach_stay_buffer_sizes(
        flat,
        flat,
        max_length=_MAX_LENGTH,
        alphabet=env.alphabet,
    )
    sampler = GraphBooleanReachStaySampler(
        num_stay=2,
        reach_formulas=flat,
        avoid_formulas=flat,
        avoid_prob=1.0,
        alphabet=env.alphabet,
        max_length=_MAX_LENGTH,
        max_nodes=max_nodes,
        max_edges=max_edges,
    )
    assert len(_sample_many(sampler)) == _NUM_SAMPLES

    # Sizing it as a plain reach-avoid sequence forgets the negated stay-avoid, and is
    # rejected rather than left to overflow.
    as_reach_avoid = reach_avoid_buffer_sizes(
        flat, flat, max_length=_MAX_LENGTH, max_depth=_MAX_LENGTH
    )
    assert as_reach_avoid[0] < max_nodes and as_reach_avoid[1] < max_edges
    with pytest.raises(ValueError, match="Graph buffers too small"):
        GraphBooleanReachStaySampler(
            num_stay=2,
            reach_formulas=flat,
            avoid_formulas=flat,
            avoid_prob=1.0,
            alphabet=env.alphabet,
            max_length=_MAX_LENGTH,
            max_nodes=as_reach_avoid[0],
            max_edges=as_reach_avoid[1],
        )


def test_coupling_shapes_are_covered():
    """Coupled steps are built from the base chain, not the vocabulary, so they can be
    wider than anything in it. Sizing must be told about the coupling."""
    env, _ = make_shipped_env("RGBZoneEnv")
    props = list(env.propositions)
    coupling = OrderedVisitCoupling(prob=1.0, reach_lookahead=2, avoid_barrier=True)
    atomic = [VarNode(p) for p in props]

    without = reach_avoid_buffer_sizes(
        atomic, atomic, max_length=_MAX_LENGTH, max_depth=_MAX_LENGTH
    )
    with_coupling = reach_avoid_buffer_sizes(
        atomic,
        atomic,
        max_length=_MAX_LENGTH,
        max_depth=_MAX_LENGTH,
        alphabet=env.alphabet,
        coupling=coupling,
    )
    assert with_coupling > without

    sampler = GraphBooleanReachAvoidSampler(
        depth=_MAX_LENGTH,
        reach_formulas=atomic,
        avoid_formulas=atomic,
        avoid_prob=1.0,
        alphabet=env.alphabet,
        max_length=_MAX_LENGTH,
        max_nodes=with_coupling[0],
        max_edges=with_coupling[1],
        coupling=coupling,
    )
    assert len(_sample_many(sampler)) == _NUM_SAMPLES


def test_undersized_buffers_fail_at_construction():
    """The guard fires when the mistake is made, not on an unlucky later draw."""
    env, vocab = _env_vocab("RGBZoneEnv")
    flat = [f for g in vocab for f in g]
    with pytest.raises(ValueError, match="Graph buffers too small"):
        GraphBooleanReachAvoidSampler(
            depth=_MAX_LENGTH,
            reach_formulas=flat,
            avoid_formulas=flat,
            avoid_prob=1.0,
            alphabet=env.alphabet,
            max_length=_MAX_LENGTH,
            max_nodes=2,
            max_edges=1,
        )


def test_coupling_undersizing_is_caught():
    """A coupling widens the shapes beyond the vocabulary, so sizing that ignores it must
    be rejected rather than overflowing at sample time."""
    env, _ = make_shipped_env("RGBZoneEnv")
    props = list(env.propositions)
    atomic = [VarNode(p) for p in props]
    coupling = OrderedVisitCoupling(prob=1.0, reach_lookahead=2, avoid_barrier=True)
    max_nodes, max_edges = reach_avoid_buffer_sizes(
        atomic, atomic, max_length=_MAX_LENGTH, max_depth=_MAX_LENGTH
    )
    with pytest.raises(ValueError, match="Graph buffers too small"):
        GraphBooleanReachAvoidSampler(
            depth=_MAX_LENGTH,
            reach_formulas=atomic,
            avoid_formulas=atomic,
            avoid_prob=1.0,
            alphabet=env.alphabet,
            max_length=_MAX_LENGTH,
            max_nodes=max_nodes,
            max_edges=max_edges,
            coupling=coupling,
        )


def test_depth_beyond_max_length_is_clamped():
    atomic = [VarNode("a"), VarNode("b")]
    assert reach_avoid_buffer_sizes(
        atomic, atomic, max_length=2, max_depth=5
    ) == reach_avoid_buffer_sizes(atomic, atomic, max_length=2, max_depth=2)


def test_empty_vocabulary_still_sizes_the_padding_graphs():
    assert reach_avoid_buffer_sizes([], [], max_length=4, max_depth=4) == (4, 1)


def test_rgb_zone_curriculum_reproduces_the_hand_set_buffers():
    """Pins the auto-sizing against the numbers a human derived.

    ``(7, 4)`` was RGBZoneEnv's hand-set ``max_nodes``/``max_edges``, and its curriculum's
    vocabulary is single props plus 2-way disjunctions at depth 2 over a length-3 budget.
    Matching it exactly is the evidence the computation is *faithful* rather than merely
    safe — an over-approximation would also never overflow, and would silently pay for it.
    """
    env, _ = make_shipped_env("RGBZoneEnv")
    formulas = FormulaCache(env.propositions, env.assignments, disj_pure_length=2)
    props_or_disj = [(formulas.props, 0.5), (formulas.disj_pure, 0.5)]
    reach_avoid = reach_avoid_buffer_sizes(
        props_or_disj, props_or_disj, max_length=3, max_depth=2
    )
    reach_stay = reach_stay_buffer_sizes(
        formulas.props,
        props_or_disj,
        max_length=3,
        alphabet=env.alphabet,
    )
    assert reach_avoid == (7, 4)
    assert reach_stay == (7, 4)


def test_combine_side_sizes_is_elementwise():
    assert combine_side_sizes((7, 2), (3, 9), (5, 5)) == (7, 9)
