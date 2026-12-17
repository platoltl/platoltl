"""Graph-sequence robustness: the formula-DAG aggregation LTL-GNN and DeepLTL shape from.

Mirrors `test_sequence_robustness.py`, which covers the clause evaluator. The two must agree on
the same formula -- that cross-check is what stops the aggregations drifting apart, since each
backbone reaches the potential through its own sequence representation.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import pytest

from platoltl.alg.common.reach_avoid.graph_reach_avoid_sequence import (
    GraphReachAvoidSequence,
)
from platoltl.alg.common.reach_avoid.jax_graph_reach_avoid_sequence import (
    JaxGraphReachAvoidSequence,
)
from platoltl.alg.common.reach_avoid.reach_avoid_sequence import EPSILON, EpsilonType
from platoltl.alg.struct_ltl.reach_avoid.jax_clause_reach_avoid_sequence import (
    JaxClauseReachAvoidSequence,
)
from platoltl.ltl.logic.assignment import Assignment
from platoltl.ltl.logic.boolean_parser import (
    BooleanNode,
    MultiAndNode,
    MultiOrNode,
    NotNode,
    VarNode,
)
from platoltl.ltl.logic.utils import compute_sat

PROPOSITIONS = ("red", "green", "purple", "yellow")
ASSIGNMENTS = (
    *(Assignment(frozenset({color})) for color in PROPOSITIONS),
    Assignment(frozenset()),
)
_RED, _GREEN, _PURPLE, _YELLOW = (VarNode(p) for p in PROPOSITIONS)

RHO = jnp.array([0.5, -0.25, -0.75, 0.1])

_MAX_NODES = 12
_MAX_EDGES = 8
_MAX_LENGTH = 3


def _seq(
    *steps: tuple[BooleanNode | EpsilonType | None, BooleanNode | None],
) -> JaxGraphReachAvoidSequence:
    """A jax graph sequence from ``(reach, avoid)`` formula pairs, padded to ``_MAX_LENGTH``."""
    graphs = [*steps] + [(None, None)] * (_MAX_LENGTH - len(steps))
    sets = [
        (
            EPSILON if isinstance(reach, EpsilonType) else _sat(reach),
            _sat(avoid),
        )
        for reach, avoid in graphs
    ]
    return JaxGraphReachAvoidSequence.from_seq(
        GraphReachAvoidSequence(sets, graphs, repeat_last=0),
        PROPOSITIONS,
        ASSIGNMENTS,
        _MAX_NODES,
        _MAX_EDGES,
    )


def _sat(formula: BooleanNode | None) -> frozenset[Assignment]:
    return frozenset() if formula is None else compute_sat(formula, ASSIGNMENTS)


# Jitted so each evaluator compiles once per sequence shape and smoothing pair; an eager call
# retraces its loop every time. Smoothing stays a static Python float: the evaluators branch on it.
@eqx.filter_jit
def _reach(seq, rho: jax.Array, conj: float = 0.0, disj: float = 0.0) -> jax.Array:
    return seq.reach_robustness(rho, conj, disj)


@eqx.filter_jit
def _avoid(seq, rho: jax.Array, conj: float = 0.0, disj: float = 0.0) -> jax.Array:
    return seq.avoid_robustness(rho, conj, disj)


def test_reach_leaf_reads_its_proposition() -> None:
    assert _reach(_seq((_GREEN, None)), RHO) == pytest.approx(-0.25)


def test_reach_conjunction_takes_the_worst_literal() -> None:
    seq = _seq((MultiAndNode([_RED, _PURPLE]), None))
    assert _reach(seq, RHO) == pytest.approx(-0.75)


def test_reach_disjunction_takes_the_best_operand() -> None:
    seq = _seq((MultiOrNode([_GREEN, _PURPLE]), None))
    assert _reach(seq, RHO) == pytest.approx(-0.25)


def test_negation_flips_its_operand() -> None:
    assert _reach(_seq((NotNode(_PURPLE), None)), RHO) == pytest.approx(0.75)


def test_absent_reach_graph_is_the_conjunction_identity() -> None:
    """An absent condition must be reward-neutral rather than dragging the aggregation down."""
    value = _reach(_seq((None, _RED)), RHO)
    assert value == pytest.approx(1.0)
    assert jnp.isfinite(value)


def test_epsilon_reach_reads_the_step_it_jumps_to() -> None:
    seq = _seq((EPSILON, None), (_GREEN, None))
    assert _reach(seq, RHO) == pytest.approx(-0.25)


def test_avoid_is_the_hazard_robustness_not_its_negation() -> None:
    """Positive inside the hazard. The wrapper negates once; a second negation here is silent."""
    assert _avoid(_seq((_GREEN, _RED)), RHO) == pytest.approx(0.5)


def test_no_avoid_graph_is_maximally_safe_and_finite() -> None:
    value = _avoid(_seq((_RED, None)), RHO)
    assert value == pytest.approx(-1.0)
    assert jnp.isfinite(value)


@pytest.mark.parametrize("smoothing", [0.0, 0.5, 1.0])
def test_smoothing_never_moves_a_value_across_zero(smoothing) -> None:
    """Sign exactness under blending, over every sign pattern of a two-operand formula."""
    seq = _seq((MultiAndNode([_RED, _GREEN]), MultiOrNode([_RED, _GREEN])))
    for a in (-0.8, -0.1, 0.1, 0.8):
        for b in (-0.8, -0.1, 0.1, 0.8):
            rho = jnp.array([a, b, 0.0, 0.0])
            assert (_reach(seq, rho, smoothing, smoothing) > 0) == (min(a, b) > 0)
            assert (_avoid(seq, rho, smoothing, smoothing) > 0) == (max(a, b) > 0)


def test_smoothing_moves_with_every_violated_operand() -> None:
    """The reason smoothing exists: a second violated operand improving must be visible."""
    worse = _seq((MultiAndNode([NotNode(_RED), _GREEN]), None))
    better = _seq((MultiAndNode([NotNode(_RED), _YELLOW]), None))
    a = _reach(worse, RHO, 0.5, 0.5)
    b = _reach(better, RHO, 0.5, 0.5)
    assert a < b < 0.0
    assert a >= -1.0


def _clause_seq(
    reach: list[tuple[int, bool]], avoid: list[list[tuple[int, bool]]], width: int = 3
) -> JaxClauseReachAvoidSequence:
    """The clause sequence for the same step the graph helper builds, for the cross-check."""

    def fill(literals):
        idx, neg = [-1] * width, [False] * width
        for j, (p, n) in enumerate(literals):
            idx[j], neg[j] = p, n
        return idx, neg

    reach_idx, reach_neg = fill(reach)
    empty_idx, empty_neg = fill(())
    max_clauses = max(len(avoid), 1)
    filled = [fill(avoid[c] if c < len(avoid) else ()) for c in range(max_clauses)]
    return JaxClauseReachAvoidSequence(
        reach=jnp.zeros((2, 1), dtype=jnp.int32),
        avoid=jnp.zeros((2, 1), dtype=jnp.int32),
        reach_clauses=jnp.array([reach_idx, empty_idx], dtype=jnp.int32),
        reach_negatives=jnp.array([reach_neg, empty_neg]),
        avoid_clauses=jnp.array(
            [[i for i, _ in filled], [empty_idx] * max_clauses], dtype=jnp.int32
        ),
        avoid_negatives=jnp.array([[n for _, n in filled], [empty_neg] * max_clauses]),
        num_avoid_clauses=jnp.array([len(avoid), 0], dtype=jnp.int32),
    )


_SATISFIED = (
    MultiAndNode([_RED, NotNode(_GREEN)]),
    MultiOrNode([_PURPLE, _YELLOW]),
    [(0, False), (1, True)],
    [[(2, False)], [(3, False)]],
)
# Every operand negative, so both smoothing blends fire; on the satisfied side they never do.
_VIOLATED = (
    MultiAndNode([_GREEN, _PURPLE]),
    MultiOrNode([MultiAndNode([_GREEN, _PURPLE]), MultiAndNode([_PURPLE, _GREEN])]),
    [(1, False), (2, False)],
    [[(1, False), (2, False)], [(2, False), (1, False)]],
)


@pytest.mark.parametrize("smoothing", [0.0, 0.5])
@pytest.mark.parametrize(
    ("reach_node", "avoid_node", "reach_lits", "avoid_lits"),
    [_SATISFIED, _VIOLATED],
    ids=["satisfied", "violated"],
)
def test_graph_and_clause_evaluators_agree(
    smoothing, reach_node, avoid_node, reach_lits, avoid_lits
) -> None:
    """Both backbones must read the same potential off the same condition."""
    graph = _seq((reach_node, avoid_node))
    clause = _clause_seq(reach_lits, avoid_lits)
    assert _reach(graph, RHO, smoothing, smoothing) == pytest.approx(
        float(_reach(clause, RHO, smoothing, smoothing)), abs=1e-6
    )
    assert _avoid(graph, RHO, smoothing, smoothing) == pytest.approx(
        float(_avoid(clause, RHO, smoothing, smoothing)), abs=1e-6
    )
