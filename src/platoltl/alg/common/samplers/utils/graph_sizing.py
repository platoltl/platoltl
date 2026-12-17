"""Automatic node/edge buffer sizing for graph-based curricula.

``JaxGraphReachAvoidSequence`` stores a whole reach-avoid *sequence* in one flat
node buffer and one flat edge buffer, so ``max_nodes`` / ``max_edges`` are totals over
every step of the sequence — not per-subgoal budgets. Eval already computes them
this way per formula (``alg.common.reach_avoid.utils.preprocessing``); this module is
the training-side peer, computing them from a curriculum's formula vocabulary instead
of from an LDBA.

Reach and avoid get their *own* buffer, both of width ``max_nodes``/``max_edges``, so
sizing is per-side: :func:`sequence_buffer_size` totals one side, and callers take the
elementwise max of the two. Pooling both vocabularies into one per-step width instead
would assume every step is simultaneously the widest reach *and* the widest avoid,
which no sequence ever is.

The sizes must be a single value shared by every stage of a curriculum:
``PredInstPrecomputedStage`` / ``PredInstMultiRandomStage`` stack per-stage samples with
``jnp.stack``, which requires a uniform buffer width (the same constraint that pins
``max_literals`` in the StructLTL curricula). So a curriculum sizes once over the union
of all its stages and passes the result to every sampler.

Over-sizing is safe (the surplus is masked-out padding) but wasteful; under-sizing is
not silent — ``_build_graph_tuple_from_parts`` raises "Exceeded max_nodes or max_edges
for the sequence."
"""

from collections.abc import Iterable, Sequence

from platoltl.alg.common.reach_avoid.utils.graph_size import compute_graph_size
from platoltl.alg.common.samplers.boolean_reach_avoid_base import (
    FormulaInput,
    OrderedVisitCoupling,
    _to_formula_groups,
)
from platoltl.ltl.logic.boolean_parser import BooleanNode, MultiAndNode, NotNode, VarNode

_MIN_COUPLED_PROPS = 2


def flatten_vocabularies(vocabularies: Iterable[FormulaInput]) -> list[BooleanNode]:
    """Flattens flat-list and weighted-group vocabularies into one formula list."""
    formulas: list[BooleanNode] = []
    for vocab in vocabularies:
        groups = _to_formula_groups(vocab)[0]
        for group in groups:
            formulas.extend(group)
    return formulas


def coupled_worst_case_formulas(
    propositions: Sequence[str], coupling: OrderedVisitCoupling
) -> list[BooleanNode]:
    """The largest reach/avoid shapes ``OrderedVisitCoupling`` can build.

    Coupled steps are built from the sampled chain of single-prop base targets, *not*
    from the vocabulary, so they can be wider than anything in it:
    ``reach_k = b_k ∧ ¬b_{k+1} ∧ … ∧ ¬b_{k+L}`` and (with a barrier)
    ``avoid_k = b_{k+1} ∧ ¬b_k``. Rather than deriving the counts analytically, build
    the worst-case shapes from real propositions and let ``compute_graph_size`` measure
    them — the two stay in step by construction.
    """
    # A coupled step needs a base target and at least one successor to look ahead to.
    if len(propositions) < _MIN_COUPLED_PROPS:
        return []
    lookahead = min(coupling.reach_lookahead, len(propositions) - 1)
    base = VarNode(propositions[0])
    nexts = [VarNode(p) for p in propositions[1 : 1 + lookahead]]
    formulas: list[BooleanNode] = [
        MultiAndNode([base, *(NotNode(n) for n in nexts)]),
    ]
    if coupling.avoid_barrier:
        formulas.append(MultiAndNode([nexts[0], NotNode(base)]))
    return formulas


def widest_step(vocabularies: Iterable[FormulaInput]) -> tuple[int, int]:
    """``(nodes, edges)`` of the widest formula across ``vocabularies``.

    Floored at the single-node graph, which is what a step costs when it draws nothing
    (no avoid, ``EPSILON``, or padding).
    """
    sizes = [compute_graph_size(f) for f in flatten_vocabularies(vocabularies)]
    return max((n for n, _ in sizes), default=1), max((e for _, e in sizes), default=0)


def sequence_buffer_size(
    step_vocabularies: Sequence[Iterable[FormulaInput]], *, max_length: int
) -> tuple[int, int]:
    """Buffer totals for one side (reach or avoid) of a padded sequence.

    ``step_vocabularies[k]`` is everything step ``k`` of that side can draw from, so a
    side whose steps differ (a reach-stay avoid: vocabulary first, then ``¬reach``) is
    expressed directly rather than as one pooled worst case. Steps past the end are
    ``None`` padding, worth one node and no edges each.

    Returns the totals floored at 1, so an empty vocabulary still produces a valid
    padding-only buffer.
    """
    if max_length < 1:
        raise ValueError(f"max_length must be >= 1, got {max_length}")
    if len(step_vocabularies) > max_length:
        raise ValueError(
            f"got {len(step_vocabularies)} step vocabularies for max_length={max_length}"
        )

    nodes = edges = 0
    for vocab in step_vocabularies:
        step_nodes, step_edges = widest_step(vocab)
        nodes += step_nodes
        edges += step_edges
    nodes += max_length - len(step_vocabularies)
    return max(nodes, 1), max(edges, 1)


def combine_side_sizes(*sides: tuple[int, int]) -> tuple[int, int]:
    """Elementwise max over per-side (or per-stage) buffer sizes.

    Reach and avoid share one width, and every stage of a curriculum shares one width,
    so both reductions are the same operation.
    """
    return max(n for n, _ in sides), max(e for _, e in sides)
