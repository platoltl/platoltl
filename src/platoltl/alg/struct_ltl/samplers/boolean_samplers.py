"""Vocabulary-based clause goal samplers for StructLTL.

Ports BooleanReachAvoidSampler and BooleanReachStaySampler from the reference
warehouse_env codebase to the GoalSampler interface, using JAX keys for
reproducibility.

The representation-agnostic sampling distributions (weighted groups, feasibility
filtering, ordered-visit coupling) live in
:mod:`platoltl.alg.common.samplers.boolean_reach_avoid_base`; ``BooleanReachAvoidSampler``
and ``BooleanReachStaySampler`` here are the clause-emitting subclasses. Their
graph-emitting peers, used by LTL-GNN / DeepLTL, are in
:mod:`platoltl.alg.common.samplers.boolean_graph_samplers`. ``OrderedVisitCoupling`` and
``FormulaInput`` are re-exported here for backward compatibility.
"""

from collections.abc import Sequence
from typing import override

import jax

from platoltl.alg.common.reach_avoid.reach_avoid_sequence import EpsilonType
from platoltl.alg.common.reach_avoid.world_types import formula_subcubes
from platoltl.alg.common.samplers.boolean_reach_avoid_base import (
    FormulaInput,
    NormalizedVocab,
    OrderedVisitCoupling,
    VocabGroup,
    _BooleanReachAvoidSamplerBase,
    _BooleanReachStaySamplerBase,
    _declare_vocabularies,
    _filter_groups,
    _realisable,
    _sample_from_groups,
    _to_formula_groups,
)
from platoltl.alg.common.samplers.goal import GoalSampler, ReachAvoidGoal
from platoltl.alg.struct_ltl.reach_avoid.boolean_reach_avoid_sequence import (
    BooleanReachAvoidSequence,
)
from platoltl.alg.struct_ltl.reach_avoid.jax_clause_reach_avoid_sequence import (
    JaxClauseReachAvoidSequence,
)
from platoltl.environments.predicates import Alphabet
from platoltl.ltl.logic.boolean_parser import (
    BooleanNode,
    FalseNode,
    MultiAndNode,
    NotNode,
    VarNode,
)
from platoltl.ltl.logic.utils import push_down_nots

__all__ = [
    "FormulaInput",
    "OrderedVisitCoupling",
    "VocabGroup",
    "BooleanReachAvoidSampler",
    "BooleanScaffoldSampler",
    "BooleanSetDownSampler",
    "BooleanReachStaySampler",
]


class BooleanReachAvoidSampler(_BooleanReachAvoidSamplerBase):
    """Clause-emitting vocabulary-based reach-avoid sampler for StructLTL.

    Inherits the full sampling distribution from
    :class:`~platoltl.alg.common.samplers.boolean_reach_avoid_base._BooleanReachAvoidSamplerBase`
    and materialises each sampled ``(reach, avoid)`` formula-pair list as a
    :class:`JaxClauseReachAvoidSequence` (with a ``FalseNode`` avoid meaning "no avoid").
    """

    max_clauses: int
    max_literals: int | None

    def __init__(
        self,
        depth: int | tuple[int, int],
        reach_formulas: FormulaInput,
        avoid_formulas: FormulaInput,
        avoid_prob: float,
        alphabet: Alphabet,
        max_length: int,
        max_clauses: int,
        max_literals: int | None = None,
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
        self.max_clauses = max_clauses
        self.max_literals = max_literals

    @override
    def _build_goal(
        self,
        reach_avoid: list[tuple[BooleanNode, BooleanNode]],
        repeat_last: int = 0,
    ) -> ReachAvoidGoal:
        boolean_seq = BooleanReachAvoidSequence(
            reach_avoid, self.alphabet.assignments, repeat_last=repeat_last
        )
        jax_seq = JaxClauseReachAvoidSequence.from_seq(
            boolean_seq,
            self.alphabet.propositions,
            self.alphabet.assignments,
            self.max_clauses,
            self.max_length,
            self.max_literals,
        )
        return ReachAvoidGoal(pred_inst_params=None, seq=jax_seq)


class BooleanScaffoldSampler(GoalSampler):
    """Scaffolds conjunction learning with a two-step reach sequence.

    Step 1: reach ``prop_a`` (sampled uniformly from ``first_pool``).
    Step 2: reach ``prop_a ∧ prop_b`` (``prop_b`` sampled uniformly from
            ``second_pool``, excluding ``prop_a`` by name).

    If ``strict=True``, step 2 also avoids ``¬prop_a``, forcing the agent to
    maintain ``prop_a`` throughout that step.

    Both pools must contain only ``VarNode`` instances (single propositions).
    """

    first_pool: tuple[VarNode, ...]
    second_pool: tuple[VarNode, ...]
    strict: bool
    alphabet: Alphabet
    max_length: int
    max_clauses: int
    max_literals: int | None

    def __init__(
        self,
        first_pool: Sequence[VarNode],
        second_pool: Sequence[VarNode],
        strict: bool,
        alphabet: Alphabet,
        max_length: int,
        max_clauses: int,
        max_literals: int | None = None,
    ):
        if max_length < 2:  # noqa: PLR2004
            raise ValueError("BooleanScaffoldSampler requires max_length >= 2")
        self.first_pool = tuple(first_pool)
        self.second_pool = tuple(second_pool)
        self.strict = strict
        self.alphabet = alphabet
        self.max_length = max_length
        self.max_clauses = max_clauses
        self.max_literals = max_literals

    @override
    def sample(self, key: jax.Array) -> ReachAvoidGoal:
        # 1. Sample prop_a from first_pool
        key, a_key = jax.random.split(key)
        a_idx = int(jax.random.randint(a_key, (), 0, len(self.first_pool)))
        prop_a = self.first_pool[a_idx]

        # 2. Sample prop_b from second_pool, excluding prop_a by name
        eligible = tuple(p for p in self.second_pool if p.name != prop_a.name)
        key, b_key = jax.random.split(key)
        b_idx = int(jax.random.randint(b_key, (), 0, len(eligible)))
        prop_b = eligible[b_idx]

        # 3. Build two-step sequence
        step2_avoid = push_down_nots(NotNode(prop_a)) if self.strict else FalseNode()
        boolean_seq = BooleanReachAvoidSequence(
            [
                (prop_a, FalseNode()),
                (MultiAndNode([prop_a, prop_b]), step2_avoid),
            ],
            self.alphabet.assignments,
        )
        jax_seq = JaxClauseReachAvoidSequence.from_seq(
            boolean_seq,
            self.alphabet.propositions,
            self.alphabet.assignments,
            self.max_clauses,
            self.max_length,
            self.max_literals,
        )
        return ReachAvoidGoal(pred_inst_params=None, seq=jax_seq)


class BooleanSetDownSampler(GoalSampler):
    """Two-step set-down sequence ``(h ∧ a, —) → (a ∧ ¬h, ¬a)``: make ``h`` false in place.

    The reach-avoid form of ``F((h ∧ a) ∧ (a U (¬h ∧ a)))``. With ``strict=False`` step 2 drops
    the ``¬a`` avoid, giving ``F((h ∧ a) ∧ F(¬h ∧ a))``. Every reach formula must be a
    conjunction of two propositions, exactly one of them in ``released`` (``h``); ``a`` is the
    other. Formulas whose two steps no world type realises are dropped at construction.
    """

    reach_vocab: NormalizedVocab
    released: frozenset[str]
    alphabet: Alphabet
    max_length: int
    max_clauses: int
    max_literals: int | None
    strict: bool

    def __init__(  # noqa: PLR0913
        self,
        reach_formulas: FormulaInput,
        released: frozenset[str],
        alphabet: Alphabet,
        max_length: int,
        max_clauses: int,
        max_literals: int | None = None,
        strict: bool = True,
    ):
        if max_length < 2:  # noqa: PLR2004
            raise ValueError("BooleanSetDownSampler requires max_length >= 2")
        self.strict = strict
        self.released = frozenset(released)
        self.alphabet = alphabet
        self.max_length = max_length
        self.max_clauses = max_clauses
        self.max_literals = max_literals
        vocab = _to_formula_groups(reach_formulas)
        for group in vocab[0]:
            for f in group:
                self._split(f)
        filtered = _filter_groups(
            vocab,
            lambda f: _realisable(
                alphabet, [formula_subcubes(alphabet, r, a) for r, a in self._steps(f)]
            ),
        )
        if filtered is None:
            raise ValueError(
                "no set-down reach formula is realisable in this alphabet; check the "
                "released and anchor predicate types"
            )
        self.reach_vocab = filtered
        _declare_vocabularies(alphabet, filtered)

    def _split(self, reach: BooleanNode) -> tuple[VarNode, VarNode]:
        """``(h, a)`` of a reach ``h ∧ a``."""
        operands = reach.operands if isinstance(reach, MultiAndNode) else ()
        if len(operands) != 2 or not all(isinstance(o, VarNode) for o in operands):  # noqa: PLR2004
            raise ValueError(
                f"set-down reach {reach} must be a conjunction of two propositions"
            )
        held = [o for o in operands if o.name in self.released]
        anchor = [o for o in operands if o.name not in self.released]
        if len(held) != 1:
            raise ValueError(
                f"set-down reach {reach} must contain exactly one released proposition "
                f"(one of {sorted(self.released)})"
            )
        return held[0], anchor[0]

    def _steps(self, reach: BooleanNode) -> list[tuple[BooleanNode, BooleanNode]]:
        held, anchor = self._split(reach)
        return [
            (reach, FalseNode()),
            (
                MultiAndNode([anchor, NotNode(held)]),
                NotNode(anchor) if self.strict else FalseNode(),
            ),
        ]

    @override
    def sample(self, key: jax.Array) -> ReachAvoidGoal:
        _, reach = _sample_from_groups(key, self.reach_vocab)
        boolean_seq = BooleanReachAvoidSequence(
            self._steps(reach), self.alphabet.assignments
        )
        jax_seq = JaxClauseReachAvoidSequence.from_seq(
            boolean_seq,
            self.alphabet.propositions,
            self.alphabet.assignments,
            self.max_clauses,
            self.max_length,
            self.max_literals,
        )
        return ReachAvoidGoal(pred_inst_params=None, seq=jax_seq)


class BooleanReachStaySampler(_BooleanReachStaySamplerBase):
    """Clause-emitting vocabulary-based reach-stay sampler for StructLTL.

    Inherits the full sampling distribution from
    :class:`~platoltl.alg.common.samplers.boolean_reach_avoid_base._BooleanReachStaySamplerBase`
    and materialises the ``(EPSILON, avoid) → (reach, ¬reach) → (reach, ¬reach)``
    sequence as a :class:`JaxClauseReachAvoidSequence`.
    """

    max_clauses: int
    max_literals: int | None

    def __init__(
        self,
        num_stay: int,
        reach_formulas: FormulaInput,
        avoid_formulas: FormulaInput,
        avoid_prob: float,
        alphabet: Alphabet,
        max_length: int,
        max_clauses: int,
        max_literals: int | None = None,
    ):
        super().__init__(
            num_stay=num_stay,
            reach_formulas=reach_formulas,
            avoid_formulas=avoid_formulas,
            avoid_prob=avoid_prob,
            alphabet=alphabet,
            max_length=max_length,
        )
        self.max_clauses = max_clauses
        self.max_literals = max_literals

    @override
    def _stay_avoid(self, reach: BooleanNode) -> BooleanNode:
        # Clauses are conjunctions of literals, so the negation must reach the literals.
        # Sufficient here (unlike the graph path) because StructLTL cannot hold a
        # disjunctive reach at all: push-down over a conjunctive reach gives a disjunction
        # of literals, but over a *disjunction of conjunctions* it gives CNF, not DNF.
        return push_down_nots(NotNode(reach))

    @override
    def _build_goal(
        self, reach_avoid: list[tuple[BooleanNode | EpsilonType, BooleanNode]]
    ) -> ReachAvoidGoal:
        boolean_seq = BooleanReachAvoidSequence(
            reach_avoid, self.alphabet.assignments, repeat_last=self.num_stay
        )
        jax_seq = JaxClauseReachAvoidSequence.from_seq(
            boolean_seq,
            self.alphabet.propositions,
            self.alphabet.assignments,
            self.max_clauses,
            self.max_length,
            self.max_literals,
        )
        return ReachAvoidGoal(pred_inst_params=None, seq=jax_seq)
