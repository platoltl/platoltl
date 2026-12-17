"""Tests for the graph-emitting Boolean reach-avoid sampler and the min-DNF eval converter.

``GraphBooleanReachAvoidSampler`` is the graph-sequence peer of StructLTL's clause-emitting
``BooleanReachAvoidSampler``: both inherit the identical vocabulary-based sampling
distribution from ``_BooleanReachAvoidSamplerBase`` and differ only in the terminal
``_build_goal`` representation. These tests pin:

  * both concrete ``_build_goal`` hooks materialise their expected Jax sequence type from
    the *same* sampled ``(reach, avoid)`` formula-pair lists — including disjunctive
    (``MultiOrNode``) reach and ``FalseNode`` ("no avoid") steps, the two shapes that
    distinguish the graph world (LTL-GNN sees reach disjuncts at eval; ``FalseNode`` avoid
    must map to a ``None`` graph, never a ``FalseNode`` the featurizer cannot handle);
  * the Espresso minimum-DNF eval converter
    (``GraphReachAvoidSequence.from_reach_avoid_sequence``) turns assignment sets into
    correct minimal boolean graphs, mapping the empty set to ``None``.
"""

import jax

from platoltl.alg.common.reach_avoid.graph_reach_avoid_sequence import (
    GraphReachAvoidSequence,
)
from platoltl.alg.common.reach_avoid.jax_graph_reach_avoid_sequence import (
    JaxGraphReachAvoidSequence,
)
from platoltl.alg.common.reach_avoid.reach_avoid_sequence import (
    EPSILON,
    ReachAvoidSequence,
)
from platoltl.alg.common.samplers.boolean_graph_samplers import (
    GraphBooleanReachAvoidSampler,
    reach_avoid_buffer_sizes,
)
from platoltl.alg.common.samplers.boolean_reach_avoid_base import (
    _BooleanReachAvoidSamplerBase,
)
from platoltl.alg.common.samplers.utils.formula_cache import FormulaCache
from platoltl.alg.struct_ltl.reach_avoid.jax_clause_reach_avoid_sequence import (
    JaxClauseReachAvoidSequence,
)
from platoltl.alg.struct_ltl.samplers.boolean_samplers import BooleanReachAvoidSampler
from platoltl.ltl.logic.boolean_parser import MultiOrNode, VarNode
from platoltl.ltl.logic.utils import compute_sat
from test.conftest import make_shipped_env

_env, _ = make_shipped_env("RGBXYWarehouseEnv")
_props = list(_env.propositions)
_assigns = tuple(_env.assignments)
_max_length = 3
_max_depth = 3
_max_clauses = 3
_max_literals = 3

_cache = FormulaCache(
    _props, _assigns, conj_length=_max_literals, disj_pure_length=_max_clauses
)

# Reach shapes BOTH representations support (single literals, conjunctions, negated
# literals) — a disjunctive reach is graph-only (a clause sequence cannot hold a MultiOrNode
# reach as one clause), so it is excluded here and exercised separately below.
_reach_vocab_shared = [
    (_cache.props, 0.4),
    (_cache.ands[0], 0.4),
    (_cache.and_nots[0], 0.2),
]
# Graph-only reach vocabulary adding disjuncts — the shape LTL-GNN sees at eval
# but StructLTL never does (its preprocessing expands reach disjuncts into separate clauses).
_reach_vocab_graph = _reach_vocab_shared + [(_cache.disj_pure, 0.3)]
_avoid_vocab = [
    (_cache.props, 0.5),
    (_cache.disj_pure, 0.5),
]

# Sized from the widest vocabulary any sampler below is given, exactly as a curriculum
# does it — the graph reach vocabulary is a superset of the shared one, so one size fits
# every sampler here.
_max_nodes, _max_edges = reach_avoid_buffer_sizes(
    _reach_vocab_graph, _avoid_vocab, max_length=_max_length, max_depth=_max_depth
)

_COMMON = {
    "alphabet": _env.alphabet,
    "max_length": _max_length,
}


# Samplers are frozen eqx Modules, so the recorder appends into this module-global list
# (reset per _capture_reach_avoid call) rather than into instance state.
_CAPTURED: list = []


class _Recorder(_BooleanReachAvoidSamplerBase):
    """Base sampler with a capturing ``_build_goal`` — records the sampled reach/avoid
    formula pairs so a test can replay them through each concrete ``_build_goal``."""

    def _build_goal(self, reach_avoid, _repeat_last=0):
        _CAPTURED.append(list(reach_avoid))
        return reach_avoid  # unused by the test


def _capture_reach_avoid(**kwargs):
    """Run the shared base sampler over 64 keys and return the sampled reach/avoid lists."""
    _CAPTURED.clear()
    recorder = _Recorder(**kwargs)
    key = jax.random.key(0)
    for _ in range(64):
        key, sk = jax.random.split(key)
        recorder.sample(sk)
    return list(_CAPTURED)


def test_graph_and_clause_build_goal_agree_on_shared_samples():
    """On reach/avoid shapes BOTH representations support, each concrete ``_build_goal``
    materialises its own Jax sequence type from the *same* base-sampled lists (the samplers
    share the base ``sample`` verbatim; only ``_build_goal`` differs)."""
    sampler_kwargs = dict(
        depth=(1, 3),
        reach_formulas=_reach_vocab_shared,
        avoid_formulas=_avoid_vocab,
        avoid_prob=0.5,
        **_COMMON,
    )
    captured = _capture_reach_avoid(**sampler_kwargs)
    assert captured, "recorder produced no samples"

    graph = GraphBooleanReachAvoidSampler(
        **sampler_kwargs, max_nodes=_max_nodes, max_edges=_max_edges
    )
    clause = BooleanReachAvoidSampler(
        **sampler_kwargs, max_clauses=_max_clauses, max_literals=_max_literals
    )

    saw_false_avoid = False
    for reach_avoid in captured:
        for _reach, avoid in reach_avoid:
            if not compute_sat(avoid, _assigns):  # FalseNode → empty sat set
                saw_false_avoid = True

        gseq = graph._build_goal(reach_avoid).seq
        cseq = clause._build_goal(reach_avoid).seq
        assert isinstance(gseq, JaxGraphReachAvoidSequence)
        assert isinstance(cseq, JaxClauseReachAvoidSequence)

    assert saw_false_avoid, "avoid_prob<1 never produced a no-avoid (FalseNode) step"


def test_graph_build_goal_handles_disjunctive_reach():
    """The graph ``_build_goal`` materialises a disjunctive (``MultiOrNode``) reach — the
    shape the clause path cannot hold as one clause — into a ``JaxGraphReachAvoidSequence``
    without error, from the graph-only reach vocabulary (props + ands + and_nots + ors)."""
    sampler_kwargs = dict(
        depth=(1, 3),
        reach_formulas=_reach_vocab_graph,
        avoid_formulas=[],
        avoid_prob=0.0,
        **_COMMON,
    )
    captured = _capture_reach_avoid(**sampler_kwargs)
    graph = GraphBooleanReachAvoidSampler(
        **sampler_kwargs, max_nodes=_max_nodes, max_edges=_max_edges
    )

    saw_disjunctive_reach = False
    for reach_avoid in captured:
        for reach, _avoid in reach_avoid:
            if isinstance(reach, MultiOrNode):
                saw_disjunctive_reach = True
        assert isinstance(
            graph._build_goal(reach_avoid).seq, JaxGraphReachAvoidSequence
        )

    assert saw_disjunctive_reach, (
        "graph reach vocabulary never produced a disjunctive reach"
    )


def test_graph_sampler_end_to_end_emits_graph_sequence():
    """The public ``sample`` path (disjunctive reach vocab, all no-avoid steps) never raises
    and always emits a ``JaxGraphReachAvoidSequence`` — guards the FalseNode-avoid → None
    mapping the graph featurizer requires (a FalseNode graph would raise a TypeError)."""
    sampler = GraphBooleanReachAvoidSampler(
        depth=(1, 3),
        reach_formulas=_reach_vocab_graph,
        avoid_formulas=[],
        avoid_prob=0.0,
        **_COMMON,
        max_nodes=_max_nodes,
        max_edges=_max_edges,
    )
    key = jax.random.key(1)
    for _ in range(64):
        key, sk = jax.random.split(key)
        goal = sampler.sample(sk)
        assert isinstance(goal.seq, JaxGraphReachAvoidSequence)


def test_min_dnf_eval_converter_synthesizes_minimal_graphs():
    """``from_reach_avoid_sequence`` turns reach/avoid assignment sets into minimal boolean
    graphs (empty set → None, epsilon reach → EPSILON), each satisfied by exactly its set."""
    p0, p1 = VarNode(_props[0]), VarNode(_props[1])
    reach0 = compute_sat(p0, _assigns)  # single-literal reach
    reach1 = compute_sat(MultiOrNode([p0, p1]), _assigns)  # disjunctive reach
    avoid1 = compute_sat(p1, _assigns)

    seq = ReachAvoidSequence(
        [
            (reach0, frozenset()),  # reach p0, no avoid
            (reach1, avoid1),  # reach p0|p1, avoid p1
            (EPSILON, frozenset()),  # epsilon reach, no avoid
        ]
    )
    graph_seq = GraphReachAvoidSequence.from_reach_avoid_sequence(seq, _env)

    (rg0, ag0), (rg1, ag1), (rg2, ag2) = graph_seq.reach_avoid_graphs

    # Step 0: single-literal reach graph, exactly reach0; no avoid → None.
    assert rg0 is not None and compute_sat(rg0, _assigns) == reach0
    assert ag0 is None

    # Step 1: disjunctive reach and a real avoid, each matching its assignment set exactly.
    assert rg1 is not None and compute_sat(rg1, _assigns) == reach1
    assert ag1 is not None and compute_sat(ag1, _assigns) == avoid1

    # Step 2: epsilon reach preserved; empty avoid → None.
    assert rg2 is EPSILON
    assert ag2 is None
