"""Representation-agnostic vocabulary-based reach-avoid and reach-stay sampling.

Holds the ``OrderedVisitCoupling`` spec, the weighted-group helpers, and the two
sampler bases, which implement the entire vocabulary-based *sampling* distribution
(depth, weighted groups, feasibility filtering, consecutive-goal dedup, ordered-visit
coupling) and end in an abstract ``_build_goal`` hook:

- ``_BooleanReachAvoidSamplerBase`` — depth-``d`` reach-avoid sequences.
- ``_BooleanReachStaySamplerBase`` — the ``EPSILON → reach → stay`` shape.

Concrete subclasses differ only in the terminal sequence representation:

- :mod:`platoltl.alg.struct_ltl.samplers.boolean_samplers` (``BooleanReachAvoidSampler``,
  ``BooleanReachStaySampler``) emit clause sequences (``JaxClauseReachAvoidSequence``)
  for StructLTL.
- :mod:`platoltl.alg.common.samplers.boolean_graph_samplers`
  (``GraphBooleanReachAvoidSampler``, ``GraphBooleanReachStaySampler``) emit graph
  sequences (``JaxGraphReachAvoidSequence``) for LTL-GNN / DeepLTL.

Both are built from the same sampled ``(reach, avoid)`` BooleanNode formula pairs.
"""

from abc import abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import jax
import jax.numpy as jnp

from platoltl.alg.common.reach_avoid.reach_avoid_sequence import EPSILON, EpsilonType
from platoltl.alg.common.reach_avoid.world_types import (
    Subcube,
    formula_subcubes,
    solve_steps,
)
from platoltl.alg.common.samplers.goal import GoalSampler, ReachAvoidGoal
from platoltl.environments.predicates import Alphabet
from platoltl.ltl.logic.assignment import Assignment
from platoltl.ltl.logic.boolean_parser import (
    BooleanNode,
    FalseNode,
    MultiAndNode,
    NotNode,
    VarNode,
)


@dataclass(frozen=True)
class VocabGroup:
    """One vocabulary group with a group weight and optional per-formula weights.

    Sampling a formula is two nested draws: the group is chosen by ``weight`` (relative
    to the other groups), then a formula within it by ``formula_weights`` (uniform when
    ``None``). The per-formula level is what carries predicate-type weighting — e.g.
    making FalloutWorld's radiation propositions rare as reach targets and common as
    avoids — without splitting a group per type.

    ``formula_weights``, when given, must be the same length as ``formulas``; every
    filtering path keeps the two in lockstep.
    """

    formulas: tuple[BooleanNode, ...]
    weight: float = 1.0
    formula_weights: tuple[float, ...] | None = None

    def __post_init__(self):
        if self.formula_weights is not None and len(self.formula_weights) != len(
            self.formulas
        ):
            raise ValueError(
                f"VocabGroup has {len(self.formulas)} formulas but "
                f"{len(self.formula_weights)} formula weights"
            )


# Input type accepted by samplers: a flat list of formulas (uniform sampling), a list of
# (group, weight) pairs for weighted group sampling, or a list of VocabGroup for weighted
# group sampling with per-formula weights.
FormulaInput = (
    Sequence[BooleanNode]
    | Sequence[tuple[Sequence[BooleanNode], float]]
    | Sequence[VocabGroup]
)

# Normalized vocabulary: (groups, group weights summing to 1, per-formula weights).
NormalizedVocab = tuple[
    tuple[tuple[BooleanNode, ...], ...],
    tuple[float, ...],
    tuple[tuple[float, ...], ...],
]


@dataclass(frozen=True)
class OrderedVisitCoupling:
    """Spec for the ordered-visit (depth-coupled) reach/avoid construction.

    Given a sampled chain of single-proposition base targets ``[b_0, …, b_{d-1}]``,
    a coupled step ``k`` is built directly from the chain rather than from the avoid
    vocabulary::

        reach_k = b_k ∧ ¬b_{k+1} ∧ … ∧ ¬b_{k+L}      (L = reach_lookahead)
        avoid_k = b_{k+1} ∧ ¬b_k                       (iff avoid_barrier)

    This reproduces the structure the eval LDBA emits for ordered single-prop targets
    (the F-family don't-park advance edge ``cur ∧ ¬next`` and the U-family parking
    barrier ``next ∧ ¬cur``), which an independently-sampled vocabulary never produces
    — the negated literal in ``reach_k`` is *exactly* the next subgoal, and the barrier
    is its reverse-polarity partner. The two eval families are two settings of this one
    spec: F-family = ``avoid_barrier=False``, U-family = ``avoid_barrier=True``.

    - ``prob`` — per-sequence probability the chain is built coupled (else the legacy
      vocabulary avoid is used, so a sampler can mix coupled and uncoupled tasks).
    - ``reach_lookahead`` — how many upcoming targets to negate into each reach (auto
      capped at the remaining chain length, so the final step is the bare ``b_{d-1}``).
    - ``avoid_barrier`` — also emit the reverse-polarity parking barrier as the avoid.

    Coupling only applies when every base target is a single ``VarNode`` (so a negation
    is a single literal); otherwise the sampler falls back to the vocabulary avoid. It
    is thus inert — and safe to expose — wherever the reach vocabulary is non-atomic.
    """

    prob: float
    reach_lookahead: int = 1
    avoid_barrier: bool = False


_EMPTY_VOCAB: NormalizedVocab = (((),), (1.0,), ((),))


def _to_formula_groups(formulas: FormulaInput) -> NormalizedVocab:
    """Normalize flat-list, (group, weight)-pair or :class:`VocabGroup` input.

    Returns ``(groups, group_weights, formula_weights)`` with ``group_weights``
    normalized to sum to 1 and ``formula_weights[i]`` either empty (uniform within group
    ``i``) or one weight per formula. A flat list is a single group of weight 1.0.
    """
    if not formulas:
        return _EMPTY_VOCAB
    first = formulas[0]  # type: ignore[index]
    if not isinstance(first, tuple | VocabGroup):
        # Flat list: single group with weight 1.0, sampled uniformly.
        return (tuple(formulas),), (1.0,), ((),)  # type: ignore[arg-type]

    as_groups = [
        g if isinstance(g, VocabGroup) else VocabGroup(tuple(g[0]), g[1])
        for g in formulas  # type: ignore[union-attr]
    ]
    # Drop empty groups (a vocabulary slot with no satisfiable formulas — e.g. a
    # 3-positive conjunction in a single-slot env) and renormalise: an empty group is
    # unsamplable and must never reach _sample_from_groups, which indexes group[i]
    # directly without re-filtering.
    kept = [g for g in as_groups if g.formulas]
    if not kept:
        return _EMPTY_VOCAB
    total = sum(g.weight for g in kept)
    return (
        tuple(tuple(g.formulas) for g in kept),
        tuple(g.weight / total for g in kept),
        tuple(tuple(g.formula_weights or ()) for g in kept),
    )


def _group_draw_weights(vocab: NormalizedVocab) -> jax.Array:
    """The weight a group is actually drawn with: its own, scaled by what is inside it.

    A group weight says how often a formula *shape* is wanted; the per-formula weights say
    which predicates are wanted. Drawing the group on its declared weight alone keeps the
    second table from ever reaching the first, because a per-formula weight only
    redistributes mass *within* the group it lives in. Measured consequence in fallout: once
    the unsatisfiable ``loc_i ∧ loc_j`` pairs are dropped, the whole ``conj2`` group is
    ``rad_0 ∧ loc_i`` -- 100% rad-mentioning -- and it is still drawn as often as ``props``,
    so a reach table saying ``rad: 0.2`` cannot suppress it. Scaling by the group's mean
    formula weight closes that: ``P(formula) ∝ group_weight × formula_weight``, which is
    what the two-level design always claimed.

    The mean, not the sum, so a group is not rewarded for being large -- the point of
    the outer table is that shape frequency is declared, not counted. A group with no
    per-formula weights (uniform within) scales by 1.0, leaving its declared weight alone.
    """
    _, group_weights, formula_weights = vocab
    scaled = [
        weight * (sum(within) / len(within) if within else 1.0)
        for weight, within in zip(group_weights, formula_weights, strict=True)
    ]
    total = sum(scaled)
    if total <= 0.0:
        raise ValueError(
            "every group has draw weight 0 -- a predicate-type weight table has zeroed "
            f"the whole vocabulary (group weights {group_weights})"
        )
    return jnp.array([s / total for s in scaled])


def _sample_from_groups(
    key: jax.Array, vocab: NormalizedVocab
) -> tuple[jax.Array, BooleanNode]:
    """Sample one formula from a normalized vocabulary. Returns (new_key, formula)."""
    groups, _group_weights, formula_weights = vocab
    key, group_key, formula_key = jax.random.split(key, 3)
    group_idx = int(
        jax.random.choice(group_key, len(groups), p=_group_draw_weights(vocab))
    )
    group = groups[group_idx]
    within = formula_weights[group_idx]
    if within:
        p = jnp.array(within)
        formula_idx = int(jax.random.choice(formula_key, len(group), p=p / p.sum()))
    else:
        formula_idx = int(jax.random.randint(formula_key, (), 0, len(group)))
    return key, group[formula_idx]


def _filter_groups(
    vocab: NormalizedVocab, keep: Callable[[BooleanNode], bool]
) -> NormalizedVocab | None:
    """Filter formulas within each group, dropping empty groups and renormalising.

    Per-formula weights are filtered in lockstep with their formulas — drop that and the
    two arrays silently misalign, reweighting the vocabulary by an arbitrary permutation
    rather than failing.

    Returns ``None`` when *nothing* survives, rather than silently handing back the
    unfiltered vocabulary. The right response depends on what was being filtered: a
    preference (don't repeat the last goal) is worth relaxing, a hard constraint
    (no world realises this) is not, and only the call site knows which it had.
    """
    groups, group_weights, formula_weights = vocab
    filtered_groups = []
    filtered_group_weights = []
    filtered_formula_weights = []
    for group, weight, within in zip(
        groups, group_weights, formula_weights, strict=True
    ):
        idx = [i for i, f in enumerate(group) if keep(f)]
        if not idx:
            continue
        filtered_groups.append(tuple(group[i] for i in idx))
        filtered_group_weights.append(weight)
        filtered_formula_weights.append(tuple(within[i] for i in idx) if within else ())
    if not filtered_groups:
        return None
    total = sum(filtered_group_weights)
    return (
        tuple(filtered_groups),
        tuple(w / total for w in filtered_group_weights),
        tuple(filtered_formula_weights),
    )


def _declare_vocabularies(alphabet: Alphabet, *vocabs: NormalizedVocab) -> None:
    """Tell ``alphabet`` which formulas it will be asked about for as long as this sampler lives.

    :meth:`Alphabet.declare_formulas` needs the *stable* population -- the formulas
    :func:`_filter_groups` rescans end to end on every avoided step -- kept apart from the
    coupled-draw nodes built fresh per sample. This is the one place that knows both, which is
    why the declaration lives at sampler construction rather than anywhere nearer the memo.
    """
    for groups, _group_weights, _formula_weights in vocabs:
        for group in groups:
            alphabet.declare_formulas(group)


def _realisable(alphabet: Alphabet, steps: list[Subcube]) -> bool:
    """Does *some* world type realise all of ``steps`` at once?

    The chain is what has to be realisable, not the steps one at a time: every step of
    ``F (_loc_2_ & !_rad_0_) & F (_rad_0_ & _loc_2_)`` is fine alone, and no fallout world
    supplies both. Satisfiability-based filtering cannot see that — it never compares two
    steps — so the sampler emitted such chains, and an agent could not win them.

    A free function rather than a method, and given the alphabet rather than the sampler,
    because it is called tens of thousands of times per sampled goal: a bound method on an
    ``eqx.Module`` goes through equinox's wrapper on every call, which measured at 80% of the
    whole sampling cost. Nothing here needs the sampler.
    """
    return solve_steps(steps, alphabet.num_world_bits) is not None


def _restrict_to_one_group(
    key: jax.Array, vocab: NormalizedVocab
) -> tuple[jax.Array, NormalizedVocab]:
    """Draw one group by weight and return the vocabulary narrowed to just that group.

    This is the ``homogeneous_group`` construction: drawing the group once per *sequence*
    instead of once per *step* makes every reach in a chain share a formula shape (all
    bare props, or all 2-way conjunctions, …), which is what eval formulas look like.
    Independent per-step draws almost never produce a uniform-shape chain once the
    vocabulary has more than a couple of groups.
    """
    groups, _group_weights, formula_weights = vocab
    key, group_key = jax.random.split(key)
    idx = int(jax.random.choice(group_key, len(groups), p=_group_draw_weights(vocab)))
    return key, ((groups[idx],), (1.0,), (formula_weights[idx],))


class _BooleanReachAvoidSamplerBase(GoalSampler):
    """Vocabulary-based reach-avoid sampler; subclasses pick the sequence representation.

    Samples reach-avoid sequences by picking from a pre-built formula vocabulary:
    - reach is sampled from ``reach_formulas`` (filtered to avoid repeating
      semantically identical consecutive goals)
    - avoid is sampled from ``avoid_formulas`` with probability ``avoid_prob``
      (filtered to ensure feasibility)

    ``coupling`` (an :class:`OrderedVisitCoupling`, or ``None`` for legacy behaviour)
    enables the ordered-visit construction: with per-sequence probability
    ``coupling.prob`` the reach/avoid clauses are built directly from the sampled chain
    of single-prop base targets — ``reach_k = b_k ∧ ¬b_{k+1}`` and (if a barrier)
    ``avoid_k = b_{k+1} ∧ ¬b_k`` — reproducing the depth-coupled structure the eval
    LDBA emits for ordered single-prop targets, which an independently-sampled avoid
    vocabulary never produces. It is the lever against the *parking* shortcut: in
    environments with redundant actuation (e.g. multiple controllable entities under an
    ∃/OR proposition), a policy can satisfy a future single-prop subgoal early by
    parking spare capacity in it, collapsing a sequence into a conjunction; the negated
    ``¬b_{k+1}`` in the reach (and the reverse-polarity barrier) forbid exactly that.
    Coupling only applies to single-``VarNode`` base targets and otherwise falls back to
    the vocabulary avoid, so it is inert where the reach vocabulary is non-atomic. See
    :class:`OrderedVisitCoupling`.

    ``reach_formulas`` and ``avoid_formulas`` accept either:
    - a flat ``Sequence[BooleanNode]`` — sampled uniformly,
    - a ``Sequence[(group, weight)]`` — group is chosen by weight, then a
      formula is drawn uniformly within that group, or
    - a ``Sequence[VocabGroup]`` — as above, but with per-formula weights inside a group.

    ``homogeneous_group`` draws the reach group once per *sequence* rather than once per
    step, so every reach in a chain shares a formula shape.

    Concrete subclasses implement :meth:`_build_goal`, converting the sampled
    ``(reach, avoid)`` formula-pair list into the final method-specific goal.
    """

    depth: tuple[int, int]
    reach_vocab: NormalizedVocab
    avoid_vocab: NormalizedVocab
    avoid_prob: float
    coupling: OrderedVisitCoupling | None
    homogeneous_group: bool
    alphabet: Alphabet
    max_length: int

    def __init__(  # noqa: PLR0913
        self,
        depth: int | tuple[int, int],
        reach_formulas: FormulaInput,
        avoid_formulas: FormulaInput,
        avoid_prob: float,
        alphabet: Alphabet,
        max_length: int,
        coupling: OrderedVisitCoupling | None = None,
        homogeneous_group: bool = False,
    ):
        if isinstance(depth, int):
            depth = (depth, depth)
        self.depth = depth
        self.reach_vocab = _to_formula_groups(reach_formulas)
        self.avoid_vocab = _to_formula_groups(avoid_formulas)
        self.avoid_prob = avoid_prob
        self.coupling = coupling
        self.homogeneous_group = homogeneous_group
        self.alphabet = alphabet
        self.max_length = max_length
        _declare_vocabularies(alphabet, self.reach_vocab, self.avoid_vocab)

    @property
    def reach_formula_groups(self) -> tuple[tuple[BooleanNode, ...], ...]:
        return self.reach_vocab[0]

    @property
    def avoid_formula_groups(self) -> tuple[tuple[BooleanNode, ...], ...]:
        return self.avoid_vocab[0]

    @abstractmethod
    def _build_goal(
        self,
        reach_avoid: list[tuple[BooleanNode, BooleanNode]],
        repeat_last: int = 0,
    ) -> ReachAvoidGoal:
        """Convert a sampled reach/avoid formula-pair list into a method-specific goal.

        ``avoid`` is a :class:`FalseNode` when the step has no avoid; representations
        map that to their own "no avoid" convention.
        """
        raise NotImplementedError

    def _coupled_reach_avoid(
        self, bases: list[BooleanNode]
    ) -> list[tuple[BooleanNode, BooleanNode]]:
        """Build the ordered-visit reach/avoid pairs from a single-prop base chain.

        ``reach_k = b_k ∧ ¬b_{k+1} ∧ … ∧ ¬b_{k+L}`` (lookahead capped at the remaining
        chain) and ``avoid_k = b_{k+1} ∧ ¬b_k`` when a barrier is requested and a next
        target exists. Consecutive bases are distinct (Pass-1 dedup), so for the
        lookahead-1 case every conjoined literal references a distinct proposition.
        """
        assert self.coupling is not None
        lookahead = self.coupling.reach_lookahead
        barrier = self.coupling.avoid_barrier
        depth = len(bases)
        reach_avoid: list[tuple[BooleanNode, BooleanNode]] = []
        for k in range(depth):
            nexts = bases[k + 1 : k + 1 + lookahead]
            if nexts:
                reach = MultiAndNode([bases[k], *(NotNode(n) for n in nexts)])
            else:
                reach = bases[k]
            if barrier and k + 1 < depth:
                avoid: BooleanNode = MultiAndNode([bases[k + 1], NotNode(bases[k])])
            else:
                avoid = FalseNode()
            reach_avoid.append((reach, avoid))
        return reach_avoid

    def _sample_reach_chain(
        self, key: jax.Array, depth: int
    ) -> tuple[
        jax.Array, list[BooleanNode], list[frozenset[Assignment]], list[Subcube]
    ]:
        """Pass 1: the reach chain, and the un-avoided subcube of each of its steps.

        Each reach excludes formulas trivially satisfied by the previous reach (no
        semantically duplicate consecutive goals), then those no world can combine with the
        chain so far. Sampling the whole chain first lets each avoid see its next target.

        The returned chain may be shorter than ``depth``: see the truncation below.
        """
        alphabet = self.alphabet
        reach_vocab = self.reach_vocab
        if self.homogeneous_group:
            key, reach_vocab = _restrict_to_one_group(key, reach_vocab)
        reaches: list[BooleanNode] = []
        reach_sats: list[frozenset[Assignment]] = []
        cubes: list[Subcube] = []
        last_reach_sat = None
        no_avoid = FalseNode()
        for _ in range(depth):
            # Dedup is a preference: a repeated goal is dull, not broken, so an empty
            # result relaxes back to the full vocabulary. Feasibility is not, so an empty
            # result truncates the chain instead — a shorter task is the honest answer
            # when no world extends this one.
            deduped = _filter_groups(
                reach_vocab,
                lambda f: not last_reach_sat
                or not alphabet.sat(f).issubset(last_reach_sat),
            )
            filtered = _filter_groups(
                deduped or reach_vocab,
                lambda f: _realisable(
                    alphabet, [*cubes, formula_subcubes(alphabet, f, no_avoid)]
                ),
            )
            if filtered is None:
                break
            key, reach = _sample_from_groups(key, filtered)
            reach_sat = alphabet.sat(reach)
            reaches.append(reach)
            reach_sats.append(reach_sat)
            cubes.append(formula_subcubes(alphabet, reach, no_avoid))
            last_reach_sat = reach_sat
        if not reaches:
            raise ValueError(
                "no reach formula in the vocabulary is satisfiable, so no goal can be "
                "sampled at all"
            )
        return key, reaches, reach_sats, cubes

    def sample(self, key: jax.Array) -> ReachAvoidGoal:
        alphabet = self.alphabet
        no_avoid = FalseNode()
        key, depth_key = jax.random.split(key)
        depth = int(jax.random.randint(depth_key, (), self.depth[0], self.depth[1] + 1))

        key, reaches, reach_sats, cubes = self._sample_reach_chain(key, depth)
        depth = len(reaches)

        # Ordered-visit coupling: with per-sequence probability, build the whole chain
        # coupled (reach/avoid drawn from the chain structure, not the avoid vocab).
        # Requires atomic (single-VarNode) base targets so a negation is one literal.
        # The barrier avoids are built, not filtered, so they get the feasibility check
        # the vocabulary avoids get from _filter_groups — and fall through when it fails.
        if self.coupling is not None and all(isinstance(r, VarNode) for r in reaches):
            key, couple_key = jax.random.split(key)
            if float(jax.random.uniform(couple_key)) < self.coupling.prob:
                coupled = self._coupled_reach_avoid(reaches)
                cubes_c = [formula_subcubes(alphabet, r, a) for r, a in coupled]
                if _realisable(alphabet, cubes_c):
                    return self._build_goal(coupled)

        # Pass 2 (uncoupled): assign each step an avoid drawn from the vocabulary with
        # probability avoid_prob, filtered for feasibility (does not block the current
        # reach nor trap the previous one, and leaves the rest of the chain winnable).
        all_avoid_empty = all(len(g) == 0 for g in self.avoid_vocab[0])
        reach_avoid: list[tuple[BooleanNode, BooleanNode]] = []
        # Invariant: the steps committed so far, followed by the un-avoided tail, are
        # realisable together. Pass 1 established it for k = 0; each step below either
        # picks an avoid that preserves it or drops the avoid, which trivially does.
        committed: list[Subcube] = []
        for k in range(depth):
            reach = reaches[k]
            reach_sat = reach_sats[k]
            prev_reach_sat = reach_sats[k - 1] if k > 0 else None

            key, avoid_prob_key = jax.random.split(key)
            if (
                all_avoid_empty
                or float(jax.random.uniform(avoid_prob_key)) > self.avoid_prob
            ):
                reach_avoid.append((reach, no_avoid))
                committed.append(cubes[k])
                continue

            filtered_avoid = _filter_groups(
                self.avoid_vocab,
                lambda f: not reach_sat.issubset(alphabet.sat(f))
                and (
                    prev_reach_sat is None
                    or not prev_reach_sat.issubset(alphabet.sat(f))
                ),
            )
            tail = cubes[k + 1 :]
            filtered_avoid = _filter_groups(
                filtered_avoid or self.avoid_vocab,
                lambda f: _realisable(
                    alphabet,
                    [*committed, formula_subcubes(alphabet, reach, f), *tail],  # noqa: B023
                ),
            )
            if filtered_avoid is None:
                # Every avoid would strand the chain; going without one always keeps it.
                reach_avoid.append((reach, no_avoid))
                committed.append(cubes[k])
                continue
            key, avoid = _sample_from_groups(key, filtered_avoid)
            reach_avoid.append((reach, avoid))
            committed.append(formula_subcubes(alphabet, reach, avoid))

        return self._build_goal(reach_avoid)


class _BooleanReachStaySamplerBase(GoalSampler):
    """Vocabulary-based reach-stay sampler; subclasses pick the sequence representation.

    Produces the three-step ``(EPSILON, avoid) → (reach, stay_avoid) → (reach,
    stay_avoid)`` shape with the last step repeated ``num_stay`` times: get anywhere
    while dodging ``avoid``, arrive at ``reach``, then hold it. ``stay_avoid`` is the
    negation of the reach, so leaving the goal violates the step.

    ``reach_formulas`` / ``avoid_formulas`` take the same flat-list or weighted-group
    input as :class:`_BooleanReachAvoidSamplerBase`. The initial avoid is filtered so it
    cannot block the reach, and is dropped entirely with probability ``1 - avoid_prob``
    (or when the avoid vocabulary is empty).
    """

    num_stay: int
    reach_vocab: NormalizedVocab
    avoid_vocab: NormalizedVocab
    avoid_prob: float
    alphabet: Alphabet
    max_length: int

    def __init__(
        self,
        num_stay: int,
        reach_formulas: FormulaInput,
        avoid_formulas: FormulaInput,
        avoid_prob: float,
        alphabet: Alphabet,
        max_length: int,
    ):
        self.num_stay = num_stay
        self.reach_vocab = _to_formula_groups(reach_formulas)
        self.avoid_vocab = _to_formula_groups(avoid_formulas)
        self.avoid_prob = avoid_prob
        self.alphabet = alphabet
        self.max_length = max_length
        _declare_vocabularies(alphabet, self.reach_vocab, self.avoid_vocab)

    @property
    def reach_formula_groups(self) -> tuple[tuple[BooleanNode, ...], ...]:
        return self.reach_vocab[0]

    @property
    def avoid_formula_groups(self) -> tuple[tuple[BooleanNode, ...], ...]:
        return self.avoid_vocab[0]

    def _stay_avoid(self, reach: BooleanNode) -> BooleanNode:
        """The "don't leave the goal" avoid: semantically the complement of the reach.

        Both representations override this, because a bare ``NotNode`` is only ever
        correct for a *literal* reach. StructLTL pushes the negation down to the literals
        (clauses are conjunctions of literals); the graph samplers re-synthesize the
        complement as minimum-cardinality DNF, which is the form eval reconstructs from
        the assignment set. This base form is the naive one and is left here only as the
        shared definition of what the two are approximating.

        A negated reach collapses rather than double-negating: FalloutWorld's reach-stay
        goal is ``¬_rad_``, whose stay-avoid is just ``_rad_``.
        """
        return reach.operand if isinstance(reach, NotNode) else NotNode(reach)

    @abstractmethod
    def _build_goal(
        self, reach_avoid: list[tuple[BooleanNode | EpsilonType, BooleanNode]]
    ) -> ReachAvoidGoal:
        """Convert the sampled reach-stay pair list into a method-specific goal.

        The first pair's reach is ``EPSILON`` (satisfied immediately — the step exists
        only to carry its avoid), and an ``avoid`` of :class:`FalseNode` means no avoid.
        Implementations apply ``repeat_last=self.num_stay``.
        """
        raise NotImplementedError

    def sample(self, key: jax.Array) -> ReachAvoidGoal:
        # No world-type feasibility check, and none is missing: the shape cannot demand
        # two things of one world. The epsilon step constrains nothing whatever its
        # avoid, and the two stay steps are the *same* step, so whatever world realises
        # one realises the other.
        key, reach = _sample_from_groups(key, self.reach_vocab)
        reach_sat = self.alphabet.sat(reach)

        key, avoid_prob_key = jax.random.split(key)
        all_avoid_empty = all(len(g) == 0 for g in self.avoid_vocab[0])
        if (
            all_avoid_empty
            or float(jax.random.uniform(avoid_prob_key)) > self.avoid_prob
        ):
            avoid: BooleanNode = FalseNode()
        else:
            # An avoid implied by the reach would make the goal unreachable.
            filtered_avoid = _filter_groups(
                self.avoid_vocab,
                lambda f: not reach_sat.issubset(self.alphabet.sat(f)),
            )
            key, avoid = _sample_from_groups(key, filtered_avoid or self.avoid_vocab)

        stay_avoid = self._stay_avoid(reach)
        return self._build_goal(
            [(EPSILON, avoid), (reach, stay_avoid), (reach, stay_avoid)]
        )
