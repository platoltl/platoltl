"""Pre-computes and caches Boolean formulas for vocabulary-based samplers."""

import itertools
import random
from collections.abc import Callable, Sequence

from platoltl.ltl.logic.assignment import Assignment
from platoltl.ltl.logic.boolean_parser import (
    BooleanNode,
    MultiAndNode,
    MultiOrNode,
    NotNode,
    VarNode,
)
from platoltl.ltl.logic.utils import compute_sat

_DISJ_CAP_SEED = 0


class FormulaCache:
    """Caches pre-computed Boolean formulas (props, negations, conjunctions, disjunctions).

    Deduplicates formulas by their set of satisfying assignments so that each
    semantically distinct formula appears exactly once. Groups are built — and
    therefore claim satisfying sets — in increasing order of syntactic complexity, so
    the compact form of a concept always wins over a wide one:

    ``props`` → ``ands`` → ``and_nots`` → ``nots`` → ``disj_pure`` → ``disj_mixed``

    ``ands`` and ``and_nots`` are lists of lists grouped by total literal count, so that
    curriculum stages can select specific clause sizes:

    - ``props``       — bare propositions (A)
    - ``ands[0]``     — 2-way conjunctions (A ∧ B)
    - ``ands[1]``     — 3-way conjunctions (A ∧ B ∧ C)
    - ``and_nots[0]`` — length-2 mixed-polarity clauses (A ∧ ¬B)
    - ``and_nots[1]`` — length-3 mixed-polarity clauses (A ∧ B ∧ ¬C, A ∧ ¬B ∧ ¬C)
    - ``nots``        — bare single negations (¬A)
    - ``disj_pure``   — disjunctions of *propositions only* (A ∨ B, A ∨ B ∨ C, …)
    - ``disj_mixed``  — disjunctions with at least one composite operand
      ((A ∧ B) ∨ C, …)

    ``nots`` is built after ``and_nots`` and before the disjunctions, and is
    *not* fed into the disjunction operand pool: ``¬A`` should claim its satisfying set as
    the two-node negation rather than as a wide disjunction over the complementary
    propositions.

    The two disjunction groups are enumerated separately because they want different
    arities. Pure-proposition disjunctions are cheap and stay complete up to
    ``disj_pure_length``; mixed ones grow as C(|props| + |composites|, r) and are held to
    ``disj_mixed_length`` (2 by default), with two independent brakes:

    - ``disj_operand_cap`` bounds how many *composite* operands enter the enumeration at
      all (propositions always all participate). This is the brake on build *time*.
    - ``disj_mixed_cap`` bounds the resulting *group size*, subsampling the surviving
      formulas. This is the brake on the sampled vocabulary itself.

    Both caps are seeded, so a given ``(env, cap)`` always yields the same vocabulary: a
    cap is part of the curriculum definition, not run-to-run nondeterminism. Capping is
    not an optimisation: the capped vocabulary is what the sampler draws from, so graph
    buffer sizes derived from it stay exact.

    ``disj_mixed_weight_fn`` makes the group cap *stratified*: formulas are drawn without
    replacement with probability proportional to the weight the caller assigns them
    (typically the same predicate-type weight the curriculum samples with), so capping
    does not silently skew the realised type marginals. Uniform when ``None``.
    """

    def __init__(
        self,
        propositions: Sequence[str],
        assignments: Sequence[Assignment],
        conj_length: int = 3,
        disj_pure_length: int = 2,
        disj_mixed_length: int = 2,
        disj_operand_cap: int | None = None,
        disj_mixed_cap: int | None = None,
        disj_mixed_weight_fn: Callable[[BooleanNode], float] | None = None,
    ):
        self.propositions = propositions
        self.assignments = tuple(assignments)
        self._sat_cache: set[frozenset[Assignment]] = set()

        self.props = self._filter_and_cache([VarNode(p) for p in self.propositions])
        self.ands = self._build_ands(conj_length)
        self.and_nots = self._build_and_nots(conj_length)
        self.nots = self._filter_and_cache([NotNode(p) for p in self.props])
        self.disj_pure = self._build_disj_pure(disj_pure_length)
        self.disj_mixed = self._build_disj_mixed(
            disj_mixed_length,
            disj_operand_cap,
            disj_mixed_cap,
            disj_mixed_weight_fn,
        )

    def _build_ands(self, conj_length: int) -> list[list[BooleanNode]]:
        return [
            self._filter_and_cache(
                [
                    MultiAndNode(list(nodes))
                    for nodes in itertools.combinations(self.props, r)
                ]
            )
            for r in range(2, conj_length + 1)
        ]

    def _build_and_nots(self, conj_length: int) -> list[list[BooleanNode]]:
        """Every clause with >=1 positive and >=1 negated literal, grouped by length.

        Positives and negatives range over disjoint proposition subsets, so both
        orderings of a cross-pair (``p ∧ ¬q`` and ``q ∧ ¬p``) are generated.
        """
        n_props = len(self.props)
        and_nots: list[list[BooleanNode]] = []
        for total_len in range(2, conj_length + 1):
            group_nodes: list[BooleanNode] = []
            for n_neg in range(1, total_len):
                n_pos = total_len - n_neg
                for pos_idx in itertools.combinations(range(n_props), n_pos):
                    pos_set = set(pos_idx)
                    neg_candidates = [i for i in range(n_props) if i not in pos_set]
                    for neg_idx in itertools.combinations(neg_candidates, n_neg):
                        group_nodes.append(
                            MultiAndNode(
                                [self.props[i] for i in pos_idx]
                                + [NotNode(self.props[j]) for j in neg_idx]
                            )
                        )
            and_nots.append(self._filter_and_cache(group_nodes))
        return and_nots

    def _build_disj_pure(self, disj_pure_length: int) -> list[BooleanNode]:
        """Disjunctions over propositions only, flattened across arities 2..length."""
        out: list[BooleanNode] = []
        for r in range(2, disj_pure_length + 1):
            out.extend(
                self._filter_and_cache(
                    [
                        MultiOrNode(list(nodes))
                        for nodes in itertools.combinations(self.props, r)
                    ]
                )
            )
        return out

    def _build_disj_mixed(
        self,
        disj_mixed_length: int,
        disj_operand_cap: int | None,
        disj_mixed_cap: int | None,
        weight_fn: Callable[[BooleanNode], float] | None,
    ) -> list[BooleanNode]:
        """Disjunctions with >=1 composite operand, flattened across arities 2..length."""
        # Only the length-2 and_nots feed disjunction-building; including the full
        # (potentially large) and_nots set would blow up the combinations.
        composites = [f for group in self.ands for f in group] + (
            self.and_nots[0] if self.and_nots else []
        )
        if disj_operand_cap is not None and len(composites) > disj_operand_cap:
            composites = random.Random(_DISJ_CAP_SEED).sample(
                composites, disj_operand_cap
            )
        if not composites:
            return []
        composite_ids = {id(f) for f in composites}
        operands = self.props + composites

        out: list[BooleanNode] = []
        for r in range(2, disj_mixed_length + 1):
            candidates = [
                MultiOrNode(list(nodes))
                for nodes in itertools.combinations(operands, r)
                if any(id(n) in composite_ids for n in nodes)
            ]
            out.extend(self._filter_and_cache(candidates))

        if disj_mixed_cap is not None and len(out) > disj_mixed_cap:
            out = _weighted_sample(out, disj_mixed_cap, weight_fn)
        return out

    def _filter_and_cache(self, formulas: list[BooleanNode]) -> list[BooleanNode]:
        filtered = []
        for f in formulas:
            sats = compute_sat(f, self.assignments)
            if sats and sats not in self._sat_cache:
                self._sat_cache.add(sats)
                filtered.append(f)
        return filtered


def _weighted_sample(
    formulas: list[BooleanNode],
    k: int,
    weight_fn: Callable[[BooleanNode], float] | None,
) -> list[BooleanNode]:
    """Seeded sample of ``k`` formulas without replacement, proportional to weight.

    Uses the Efraimidis-Spirakis key ``u ** (1 / w)``: taking the ``k`` largest keys is
    equivalent to successive weighted draws without replacement. Falls back to a uniform
    sample when no weight function is supplied. Input order is preserved in the output so
    the vocabulary stays stable and inspectable.
    """
    rng = random.Random(_DISJ_CAP_SEED)
    if weight_fn is None:
        chosen = set(rng.sample(range(len(formulas)), k))
    else:
        keys = []
        for i, f in enumerate(formulas):
            w = weight_fn(f)
            if w <= 0.0:
                continue
            keys.append((rng.random() ** (1.0 / w), i))
        keys.sort(reverse=True)
        chosen = {i for _, i in keys[:k]}
    return [f for i, f in enumerate(formulas) if i in chosen]
