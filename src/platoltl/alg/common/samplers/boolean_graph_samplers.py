"""Vocabulary-based graph goal samplers for LTL-GNN / DeepLTL.

``GraphBooleanReachAvoidSampler`` and ``GraphBooleanReachStaySampler`` are the
graph-emitting peers of StructLTL's ``BooleanReachAvoidSampler`` /
``BooleanReachStaySampler``: they inherit the identical vocabulary-based sampling
distributions from :mod:`platoltl.alg.common.samplers.boolean_reach_avoid_base` and
materialise each sampled ``(reach, avoid)`` formula-pair list as a
:class:`JaxGraphReachAvoidSequence` instead of a clause sequence.

Unlike the clause world — where StructLTL's ``preprocess_formulas`` expands a disjunctive
reach into separate single-clause sequences — the graph world keeps a disjunctive
(``MultiOrNode``) reach as one graph, so LTL-GNN *does* see reach disjuncts at eval time.
The matching curricula therefore extend the reach vocabulary with disjuncts (``cache.ors``).
"""

from typing import override

from platoltl.alg.common.reach_avoid.graph_reach_avoid_sequence import (
    GraphReachAvoidSequence,
)
from platoltl.alg.common.reach_avoid.jax_graph_reach_avoid_sequence import (
    JaxGraphReachAvoidSequence,
)
from platoltl.alg.common.reach_avoid.reach_avoid_sequence import EPSILON, EpsilonType
from platoltl.alg.common.samplers.boolean_reach_avoid_base import (
    FormulaInput,
    OrderedVisitCoupling,
    _BooleanReachAvoidSamplerBase,
    _BooleanReachStaySamplerBase,
)
from platoltl.alg.common.samplers.goal import ReachAvoidGoal
from platoltl.alg.common.samplers.utils.graph_sizing import (
    combine_side_sizes,
    coupled_worst_case_formulas,
    flatten_vocabularies,
    sequence_buffer_size,
)
from platoltl.environments.predicates import Alphabet
from platoltl.ltl.logic.assignment import Assignment
from platoltl.ltl.logic.boolean_parser import BooleanNode, FalseNode
from platoltl.ltl.logic.utils import compute_sat, synthesize_formula

# (EPSILON, avoid) → (reach, stay) → (reach, stay); see _BooleanReachStaySamplerBase.
_REACH_STAY_STEPS = 3

__all__ = [
    "GraphBooleanReachAvoidSampler",
    "GraphBooleanReachStaySampler",
    "graph_sequence",
    "graph_stay_avoid",
    "reach_avoid_buffer_sizes",
    "reach_stay_buffer_sizes",
]


def graph_stay_avoid(reach: BooleanNode, alphabet: Alphabet) -> BooleanNode:
    """The graph world's "don't leave the goal" avoid: the reach's complement, in min-DNF.

    Training materialises the sampled formula verbatim, while eval reconstructs every
    formula from its assignment set with ``synthesize_formula`` (see
    ``GraphReachAvoidSequence.from_reach_avoid_sequence``). For everything drawn from the
    vocabulary that is harmless — the ``FormulaCache`` is already minimum-cardinality DNF,
    so the two agree. The stay-avoid is the one shape built *outside* the vocabulary, and
    the naive ``NotNode(reach)`` is not DNF for any composite reach: warehouse's graph
    reach-stay vocabulary is 398 formulas, of which 390 negate into a non-DNF tree that
    eval never shows the model (worst case 9 nodes trained vs 20 at eval, sharing almost
    no structure).

    So synthesize it the way eval will, from the complement assignment set. Pushing the
    negation down (StructLTL's fix) is *not* enough here: over a disjunction of
    conjunctions, which is the form the graph backbone alone can hold,
    ``¬((a∧b) ∨ (c∧d∧e))`` pushes down to ``(¬a∨¬b) ∧ (¬c∨¬d∨¬e)``, which is CNF.

    An unsatisfiable stay-avoid (a reach true under every environment assignment) becomes
    ``FalseNode``, the samplers' "no avoid", which :func:`graph_sequence` maps to the
    ``None`` graph — matching eval's treatment of an empty avoid set.
    """
    possible = frozenset(alphabet.assignments)
    complement = possible - compute_sat(reach, alphabet.assignments)
    if not complement:
        return FalseNode()
    return synthesize_formula(complement, possible, alphabet.propositions)


def reach_avoid_buffer_sizes(
    reach_formulas: FormulaInput,
    avoid_formulas: FormulaInput,
    *,
    max_length: int,
    max_depth: int,
    alphabet: Alphabet | None = None,
    coupling: OrderedVisitCoupling | None = None,
) -> tuple[int, int]:
    """``(max_nodes, max_edges)`` needed by a :class:`GraphBooleanReachAvoidSampler`.

    A curriculum calls this over the union of every stage's vocabulary and its deepest
    stage, then hands one size to every sampler (the stages stack with ``jnp.stack``, so
    the width must be uniform). Each sampler re-runs it on its own vocabulary at
    construction and raises if the buffers it was handed are too small.

    Every one of the ``max_depth`` real steps is sized for the widest formula in its
    side's vocabulary; the remaining ``max_length - max_depth`` steps are 1-node padding.
    Coupled shapes are folded into both sides, since a coupling replaces both the reach
    and the avoid of a step.

    ``alphabet`` is consulted only for a coupling, whose shapes are built from the
    propositions rather than from the vocabulary -- and is *required* in that case rather
    than defaulted, because the two mistakes are not symmetric: an empty proposition list
    makes the coupled worst case empty, which under-sizes the buffers silently and
    overflows on some later unlucky draw.
    """
    depth = min(max_depth, max_length)
    if coupling is not None and alphabet is None:
        raise ValueError(
            "sizing a coupled sampler needs the alphabet the coupling draws over: the "
            "coupled shapes come from the propositions, not from the vocabulary."
        )
    coupled = (
        coupled_worst_case_formulas(alphabet.propositions, coupling)
        if coupling is not None and alphabet is not None
        else []
    )
    return combine_side_sizes(
        sequence_buffer_size(
            [[reach_formulas, coupled]] * depth, max_length=max_length
        ),
        sequence_buffer_size(
            [[avoid_formulas, coupled]] * depth, max_length=max_length
        ),
    )


def reach_stay_buffer_sizes(
    reach_formulas: FormulaInput,
    avoid_formulas: FormulaInput,
    *,
    max_length: int,
    alphabet: Alphabet,
) -> tuple[int, int]:
    """``(max_nodes, max_edges)`` needed by a :class:`GraphBooleanReachStaySampler`.

    Reach-stay is not a reach-avoid sequence with a different depth — its two sides have
    different per-step shapes, and getting that wrong by hand is easy in both directions:

    * the avoid side draws from the vocabulary only on the first step; every later step
      carries the reach's complement, which is not in the vocabulary at all. Those shapes
      are *measured* via :func:`graph_stay_avoid` rather than derived, so they cannot
      drift from it. (This is why the env's alphabet is needed here:
      the complement is synthesized, not built syntactically, and its size does not follow
      from the reach's.)
    * the reach side is only ever ``EPSILON`` then the reach, so it is far narrower than
      the avoid side — but every step of it is real, with no padding headroom to discount.
    """
    reach = flatten_vocabularies([reach_formulas])
    stay = [graph_stay_avoid(f, alphabet) for f in reach]
    # (EPSILON, avoid) → (reach, stay) → (reach, stay), truncated if the budget is shorter.
    num_hold = min(_REACH_STAY_STEPS, max_length) - 1
    return combine_side_sizes(
        sequence_buffer_size(
            [[], *([[reach]] * num_hold)],  # EPSILON, then the reach
            max_length=max_length,
        ),
        sequence_buffer_size(
            [[avoid_formulas], *([[stay]] * num_hold)],
            max_length=max_length,
        ),
    )


def _check_buffer_sizes(sampler, needed: tuple[int, int], *, max_depth: int) -> None:
    """Fails loudly if a sampler's ``max_nodes``/``max_edges`` cannot hold its own worst
    case.

    The buffers are sized once per curriculum, over the union of every stage's
    vocabulary (they must be uniform for ``jnp.stack``), so a stage's own depth and
    vocabulary are not what produced them. Without this check, widening one stage —
    deeper sequences, a wider formula group, a coupling — would either overflow far away
    at sample time or, worse, look fine until an unlucky draw. Checking at construction
    ties the failure to the stage that caused it.
    """
    needed_nodes, needed_edges = needed
    if sampler.max_nodes < needed_nodes or sampler.max_edges < needed_edges:
        raise ValueError(
            f"Graph buffers too small for this sampler: got "
            f"max_nodes={sampler.max_nodes}, max_edges={sampler.max_edges}; needs at "
            f"least max_nodes={needed_nodes}, max_edges={needed_edges} for depth "
            f"{max_depth} over its vocabulary. Size the curriculum over EVERY stage's "
            f"vocabulary and depth (reach_avoid_buffer_sizes / reach_stay_buffer_sizes, "
            f"elementwise max)."
        )


def graph_sequence(
    sampler,
    reach_avoid: list[tuple[BooleanNode | EpsilonType, BooleanNode]],
    repeat_last: int,
) -> GraphReachAvoidSequence:
    """Turn sampled ``(reach, avoid)`` formula pairs into a ``GraphReachAvoidSequence``.

    A ``FalseNode`` avoid (the "no avoid" convention of the sampling bases) becomes the
    graph world's ``None`` graph with an empty assignment set; ``EPSILON`` is carried
    through as both graph and assignment set. The sequence is padded to ``max_length``
    with ``(None, None)`` steps so every sampled goal stacks to a uniform width.

    Split out of :func:`_materialise` (which goes on to the Jax form) so the boolean
    sequence a sampler produces can be inspected on its own — the graphs and their
    assignment sets are both consumed downstream, by the model and by the acceptance
    check respectively, and their agreement is only visible before batching.
    """
    graphs: list[tuple[BooleanNode | EpsilonType | None, BooleanNode | None]] = []
    assignment_sets = []
    for reach, avoid in reach_avoid:
        if isinstance(reach, EpsilonType):
            reach_set: frozenset[Assignment] | EpsilonType = EPSILON
        else:
            reach_set = compute_sat(reach, sampler.alphabet.assignments)
        if isinstance(avoid, FalseNode):
            avoid_graph: BooleanNode | None = None
            avoid_set: frozenset[Assignment] = frozenset()
        else:
            avoid_graph = avoid
            avoid_set = compute_sat(avoid, sampler.alphabet.assignments)
        graphs.append((reach, avoid_graph))
        assignment_sets.append((reach_set, avoid_set))

    num_padding = sampler.max_length - len(graphs)
    if num_padding > 0:
        graphs.extend([(None, None)] * num_padding)
        assignment_sets.extend([(frozenset(), frozenset())] * num_padding)

    return GraphReachAvoidSequence(assignment_sets, graphs, repeat_last=repeat_last)


def _materialise(
    sampler,
    reach_avoid: list[tuple[BooleanNode | EpsilonType, BooleanNode]],
    repeat_last: int,
) -> ReachAvoidGoal:
    """Build the boolean sequence, then its padded Jax form, as one goal."""
    jax_seq = JaxGraphReachAvoidSequence.from_seq(
        graph_sequence(sampler, reach_avoid, repeat_last),
        sampler.alphabet.propositions,
        sampler.alphabet.assignments,
        sampler.max_nodes,
        sampler.max_edges,
    )
    return ReachAvoidGoal(pred_inst_params=None, seq=jax_seq)


class GraphBooleanReachAvoidSampler(_BooleanReachAvoidSamplerBase):
    """Graph-emitting vocabulary-based reach-avoid sampler for LTL-GNN / DeepLTL.

    Same sampling distribution as ``BooleanReachAvoidSampler``; emits a
    :class:`JaxGraphReachAvoidSequence`. Each sampled ``(reach, avoid)`` BooleanNode pair
    becomes a graph pair, with satisfying-assignment sets computed via ``compute_sat``; a
    ``FalseNode`` avoid (no avoid) maps to the graph-world ``None`` graph / empty set. The
    sequence is padded to ``max_length`` with ``(None, None)`` steps (mirroring the other
    graph samplers), and node/edge buffers are sized by ``max_nodes`` / ``max_edges``.
    """

    max_nodes: int
    max_edges: int

    def __init__(
        self,
        depth: int | tuple[int, int],
        reach_formulas: FormulaInput,
        avoid_formulas: FormulaInput,
        avoid_prob: float,
        alphabet: Alphabet,
        max_length: int,
        max_nodes: int,
        max_edges: int,
        coupling: OrderedVisitCoupling | None = None,
        homogeneous_group: bool = False,
    ):
        super().__init__(
            depth=depth,
            reach_formulas=reach_formulas,
            avoid_formulas=avoid_formulas,
            avoid_prob=avoid_prob,
            alphabet=alphabet,
            max_length=max_length,
            coupling=coupling,
            homogeneous_group=homogeneous_group,
        )
        self.max_nodes = max_nodes
        self.max_edges = max_edges
        _check_buffer_sizes(
            self,
            reach_avoid_buffer_sizes(
                [f for g in self.reach_formula_groups for f in g],
                [f for g in self.avoid_formula_groups for f in g],
                max_length=self.max_length,
                max_depth=self.depth[1],
                alphabet=self.alphabet,
                coupling=self.coupling,
            ),
            max_depth=self.depth[1],
        )

    @override
    def _build_goal(
        self,
        reach_avoid: list[tuple[BooleanNode, BooleanNode]],
        repeat_last: int = 0,
    ) -> ReachAvoidGoal:
        return _materialise(self, reach_avoid, repeat_last)


class GraphBooleanReachStaySampler(_BooleanReachStaySamplerBase):
    """Graph-emitting vocabulary-based reach-stay sampler for LTL-GNN / DeepLTL.

    Same sampling distribution as ``BooleanReachStaySampler``; emits a
    :class:`JaxGraphReachAvoidSequence`. The stay-avoid is re-synthesized as minimum-DNF
    via :func:`graph_stay_avoid` so the graph trained on matches the one eval rebuilds
    from the same assignment set.
    """

    max_nodes: int
    max_edges: int

    def __init__(
        self,
        num_stay: int,
        reach_formulas: FormulaInput,
        avoid_formulas: FormulaInput,
        avoid_prob: float,
        alphabet: Alphabet,
        max_length: int,
        max_nodes: int,
        max_edges: int,
    ):
        super().__init__(
            num_stay=num_stay,
            reach_formulas=reach_formulas,
            avoid_formulas=avoid_formulas,
            avoid_prob=avoid_prob,
            alphabet=alphabet,
            max_length=max_length,
        )
        self.max_nodes = max_nodes
        self.max_edges = max_edges
        _check_buffer_sizes(
            self,
            reach_stay_buffer_sizes(
                [f for g in self.reach_formula_groups for f in g],
                [f for g in self.avoid_formula_groups for f in g],
                max_length=self.max_length,
                alphabet=self.alphabet,
            ),
            max_depth=self.max_length,
        )

    @override
    def _stay_avoid(self, reach: BooleanNode) -> BooleanNode:
        return graph_stay_avoid(reach, self.alphabet)

    @override
    def _build_goal(
        self, reach_avoid: list[tuple[BooleanNode | EpsilonType, BooleanNode]]
    ) -> ReachAvoidGoal:
        # Drop the trailing stay step if the sequence budget cannot hold it, matching
        # the sampler this replaces.
        return _materialise(self, reach_avoid[: self.max_length], self.num_stay)
