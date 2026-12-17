"""Tests for JaxGraphReachAvoidSequence construction and manipulation.

The sequences are built here from explicit formulas rather than drawn from a sampler:
what is under test is the Jax materialisation (``from_seq`` / ``from_state_to_seqs`` /
``advance`` / batching), and a fixed set of steps pins the shapes it must produce without
the test also depending on a sampling distribution.
"""

from platoltl.alg.common.reach_avoid.graph_reach_avoid_sequence import (
    GraphReachAvoidSequence,
)
from platoltl.alg.common.reach_avoid.jax_graph_reach_avoid_sequence import (
    JaxGraphReachAvoidSequence,
)
from platoltl.alg.common.reach_avoid.reach_avoid_sequence import EPSILON, EpsilonType
from platoltl.alg.common.reach_avoid.utils.preprocessing import _batch_graph_sequences
from platoltl.ltl.logic.assignment import Assignment
from platoltl.ltl.logic.boolean_parser import BooleanNode, MultiOrNode, NotNode, VarNode
from platoltl.ltl.logic.utils import compute_sat

propositions = ("red", "green", "purple", "yellow")
# A tuple, since compute_sat caches on it.
assignments = (
    *(Assignment(frozenset({color})) for color in propositions),
    Assignment(frozenset()),
)
_max_nodes = 7
_max_edges = 4
_max_length = 3

_RED, _GREEN, _PURPLE, _YELLOW = (VarNode(p) for p in propositions)


def _seq(
    *steps: tuple[BooleanNode | EpsilonType | None, BooleanNode | None],
    repeat_last: int = 0,
) -> GraphReachAvoidSequence:
    """A graph sequence from ``(reach, avoid)`` formula pairs, padded to ``_max_length``.

    Mirrors what the samplers' ``_materialise`` does: ``None`` is the "no graph" step
    (empty assignment set), ``EPSILON`` is carried through as both graph and set.
    """
    graphs = list(steps)
    graphs += [(None, None)] * (_max_length - len(graphs))
    sets = []
    for reach, avoid in graphs:
        reach_set = EPSILON if isinstance(reach, EpsilonType) else _sat(reach)
        sets.append((reach_set, _sat(avoid)))
    return GraphReachAvoidSequence(sets, graphs, repeat_last=repeat_last)


def _sat(formula: BooleanNode | None) -> frozenset[Assignment]:
    return frozenset() if formula is None else compute_sat(formula, assignments)


def _reach_avoid_seqs() -> list[GraphReachAvoidSequence]:
    """Depth-2 reach-avoid sequences spanning single, disjunctive and absent formulas."""
    return [
        _seq((_RED, _GREEN), (_PURPLE, None)),
        _seq((MultiOrNode([_RED, _GREEN]), _YELLOW), (_PURPLE, _RED)),
        _seq((_RED, None), (MultiOrNode([_GREEN, _PURPLE]), _YELLOW)),
    ]


def test_seq_to_jax_and_advance():
    for graph_seq in _reach_avoid_seqs():
        jax_seq = JaxGraphReachAvoidSequence.from_seq(
            graph_seq, propositions, assignments, _max_nodes, _max_edges
        )

        assert jax_seq.reach.shape[0] == _max_length
        assert jax_seq.avoid.shape[0] == _max_length
        assert jax_seq.reach_graphs is not None
        assert jax_seq.avoid_graphs is not None

        # Advance should not crash and should maintain shapes
        advanced = jax_seq.advance()
        assert advanced.reach.shape == jax_seq.reach.shape
        assert advanced.avoid.shape == jax_seq.avoid.shape

        # Double advance
        advanced.advance()


def test_reach_stay_seq_to_jax_and_advance():
    """The reach-stay shape: ``(EPSILON, avoid) → (reach, ¬reach) → (reach, ¬reach)``."""
    for reach in (_RED, _GREEN):
        graph_seq = _seq(
            (EPSILON, _YELLOW),
            (reach, NotNode(reach)),
            (reach, NotNode(reach)),
            repeat_last=60,
        )
        jax_seq = JaxGraphReachAvoidSequence.from_seq(
            graph_seq, propositions, assignments, _max_nodes, _max_edges
        )

        assert jax_seq.reach.shape[0] == _max_length
        assert jax_seq.repeat_last == 60

        advanced = jax_seq.advance()
        assert advanced.reach.shape == jax_seq.reach.shape
        advanced.advance()


def test_batch_to_jax():
    graph_seqs = _reach_avoid_seqs() * 2

    state_to_seqs = {
        0: graph_seqs[0:3],
        1: graph_seqs[3:6],
    }
    jax_seq = JaxGraphReachAvoidSequence.from_state_to_seqs(
        state_to_seqs, propositions, assignments, _max_nodes, _max_edges
    )

    # Shape: (num_states, num_seqs_per_state, max_length, ...)
    assert jax_seq.reach.shape[0] == 2  # states
    assert jax_seq.reach.shape[1] == 3  # seqs per state
    assert jax_seq.reach.shape[2] == _max_length


def test_batch_graph_sequences():
    num_batches = 3

    jax_seqs = []
    for _ in range(num_batches):
        graph_seqs = _reach_avoid_seqs() * 2
        for graph_seq in graph_seqs:
            graph_seq.repeat_last = 1

        state_to_seqs = {
            0: graph_seqs[0:3],
            1: graph_seqs[3:6],
        }
        jax_seqs.append(
            JaxGraphReachAvoidSequence.from_state_to_seqs(
                state_to_seqs, propositions, assignments, _max_nodes, _max_edges
            )
        )

    batched = _batch_graph_sequences(jax_seqs)

    # Shape: (num_batches, num_states, num_seqs_per_state, max_length, ...)
    assert batched.reach.shape[0] == num_batches
    assert batched.reach.shape[1] == 2
    assert batched.reach.shape[2] == 3
