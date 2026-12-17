"""Syntactic extraction of first-step reach/avoid subgoal candidates from closure states.

The formula-closure grammar (the reach-avoid formula samplers and their progressions) only
ever produces states that are `true`, `false`, `F(head & tail)` / `F(head)` chains,
`(!avoid U (head & tail))` chains, or disjunctions of those, where `head` is a positive
propositional DNF (a disjunction of conjunctions) and `avoid` a positive propositional
formula. Each candidate is one conjunction clause from the head DNF paired with the state's
hazard clauses -- the DNF of the negated safe side; shaping evaluates all candidates and
commits to one per closure state (P2BRS Appendix I.3).

Extraction is purely syntactic -- no LDBA construction -- so it runs at bank-precompute time
with no Rabinizer/Java dependency.
"""

from typing import NamedTuple

import numpy as np

from platoltl.alg.ltl2action.closure.formula_closure import FormulaClosureGraph
from platoltl.ltl.progression.ltl_parser import (
    AndNode,
    EventuallyNode,
    FalseNode,
    LTLNode,
    NotNode,
    OrNode,
    TrueNode,
    UntilNode,
    VarNode,
)

Clause = tuple[str, ...]


class Candidate(NamedTuple):
    """One first-step subgoal: a reach conjunction clause and the hazard clauses to avoid."""

    reach: Clause
    avoid: tuple[Clause, ...]


def constant_fold(node: LTLNode) -> LTLNode:
    """Eliminate embedded true/false literals by boolean identities.

    `simplify` returns the raw progression output when Spot's simplification is much longer,
    so closure states can carry the true/false literals progression substitutes for atoms.
    Folding restores the grammar the extractor dispatches on.
    """
    match node:
        case AndNode(left=left, right=right):
            left, right = constant_fold(left), constant_fold(right)
            if isinstance(left, FalseNode) or isinstance(right, FalseNode):
                return FalseNode()
            if isinstance(left, TrueNode):
                return right
            if isinstance(right, TrueNode):
                return left
            return AndNode(left, right)
        case OrNode(left=left, right=right):
            left, right = constant_fold(left), constant_fold(right)
            if isinstance(left, TrueNode) or isinstance(right, TrueNode):
                return TrueNode()
            if isinstance(left, FalseNode):
                return right
            if isinstance(right, FalseNode):
                return left
            return OrNode(left, right)
        case NotNode(operand=operand):
            operand = constant_fold(operand)
            if isinstance(operand, TrueNode):
                return FalseNode()
            if isinstance(operand, FalseNode):
                return TrueNode()
            return NotNode(operand)
        case EventuallyNode(operand=operand):
            operand = constant_fold(operand)
            if isinstance(operand, TrueNode | FalseNode):
                return operand
            return EventuallyNode(operand)
        case UntilNode(left=left, right=right):
            left, right = constant_fold(left), constant_fold(right)
            if isinstance(right, TrueNode | FalseNode):
                return right
            if isinstance(left, FalseNode):
                return right
            if isinstance(left, TrueNode):
                return EventuallyNode(right)
            return UntilNode(left, right)
        case _:
            return node


def _is_propositional(node: LTLNode) -> bool:
    """True for a positive propositional formula (Var, And, Or -- no negation)."""
    match node:
        case VarNode():
            return True
        case AndNode(left=left, right=right) | OrNode(left=left, right=right):
            return _is_propositional(left) and _is_propositional(right)
        case _:
            return False


def _merge_clauses(left: Clause, right: Clause) -> Clause:
    """Conjoin two clauses, deduplicating repeated literals in first-seen order."""
    return tuple(dict.fromkeys(left + right))


def _dnf_clauses(node: LTLNode) -> list[Clause]:
    """DNF clauses of a positive propositional formula."""
    match node:
        case VarNode(name=name):
            return [(name,)]
        case OrNode(left=left, right=right):
            return _dnf_clauses(left) + _dnf_clauses(right)
        case AndNode(left=left, right=right):
            return [
                _merge_clauses(lc, rc)
                for lc in _dnf_clauses(left)
                for rc in _dnf_clauses(right)
            ]
        case _:
            raise ValueError(
                f"Expected a positive propositional formula, got {node!r}. "
                "The closure state is outside the reach-avoid grammar; extend the extractor "
                "or fix the formula sampler."
            )


def _split_disjuncts(node: LTLNode) -> list[LTLNode]:
    match node:
        case OrNode(left=left, right=right):
            return _split_disjuncts(left) + _split_disjuncts(right)
        case _:
            return [node]


def _split_conjuncts(node: LTLNode) -> list[LTLNode]:
    match node:
        case AndNode(left=left, right=right):
            return _split_conjuncts(left) + _split_conjuncts(right)
        case _:
            return [node]


def _is_temporal_tail(node: LTLNode) -> bool:
    """True for a subtree that can be a chain tail: F/U chains or disjunctions of them.

    Rejecting anything else (a negated proposition, say) keeps a head's obligations from
    being silently classified as a tail and dropped from the candidate.
    """
    match node:
        case EventuallyNode() | UntilNode():
            return True
        case OrNode(left=left, right=right):
            return _is_temporal_tail(left) and _is_temporal_tail(right)
        case _:
            return False


def _branch_heads_and_tail(
    branch: LTLNode, body: LTLNode
) -> tuple[list[Clause], LTLNode | None]:
    """Reach clauses and temporal tail of one chain body branch.

    A branch is `head` or `head & tail`: flattening its And spine, the positive
    propositional conjuncts form the head (conjoined as a DNF product) and the single
    temporal conjunct is the tail, None for head-only branches. The tail node is returned
    unrebuilt so the caller's fallback equality test compares original subtrees.
    """
    propositional = []
    temporal = []
    for conjunct in _split_conjuncts(branch):
        if _is_propositional(conjunct):
            propositional.append(conjunct)
        elif _is_temporal_tail(conjunct):
            temporal.append(conjunct)
        else:
            raise ValueError(
                f"Conjunct {conjunct!r} of branch {branch!r} in body {body!r} is neither "
                "a positive propositional head nor an F/U tail. The closure state is "
                "outside the reach-avoid grammar; extend the extractor or fix the formula "
                "sampler."
            )
    if not propositional or len(temporal) > 1:
        raise ValueError(
            f"Expected `head` or `head & tail` with a positive propositional head and at "
            f"most one temporal conjunct, got {branch!r} in body {body!r}. The closure "
            "state is outside the reach-avoid grammar; extend the extractor or fix the "
            "formula sampler."
        )
    clauses = _dnf_clauses(propositional[0])
    for conjunct in propositional[1:]:
        clauses = [
            _merge_clauses(lc, rc) for lc in clauses for rc in _dnf_clauses(conjunct)
        ]
    return clauses, temporal[0] if temporal else None


def _disjunct_candidates(
    disjunct: LTLNode, state_disjuncts: list[LTLNode]
) -> list[Candidate]:
    """Candidates of one top-level state disjunct, fallback branches excluded.

    Progression keeps the unprogressed chain as a disjunct (`prog(F psi) = prog(psi) | F psi`),
    so a branch whose tail equals another disjunct of the state -- or the disjunct's own root
    rebuilt over a sibling branch, when Spot merges same-rooted disjuncts into one body -- is
    a fallback: reaching its head leaves the remaining obligation unchanged. It yields no
    candidate; otherwise the shaping commit ranks re-entering the zone just left as maximal
    progress.
    """
    match disjunct:
        case EventuallyNode(operand=body):
            avoid: tuple[Clause, ...] = ()
            rebuild = EventuallyNode
        case UntilNode(left=left, right=body):
            avoid = tuple(_hazard_clauses(left))
            rebuild = lambda branch: UntilNode(left, branch)
        case _:
            raise ValueError(
                f"Closure state disjunct {disjunct!r} is outside the reach-avoid grammar "
                "(F/U after constant folding); extend the extractor or fix the formula "
                "sampler."
            )
    branches = _split_disjuncts(body)
    candidates: list[Candidate] = []
    for branch in branches:
        heads, tail = _branch_heads_and_tail(branch, body)
        if tail is not None and (
            any(tail == other for other in state_disjuncts if other is not disjunct)
            or any(
                tail == rebuild(sibling)
                for sibling in branches
                if sibling is not branch
            )
        ):
            continue
        candidates += [Candidate(head, avoid) for head in heads]
    return candidates


def _hazard_clauses(node: LTLNode) -> list[Clause]:
    """Hazard DNF of an until's left (safe) side: the clauses of its negation.

    Accepts any negation of a positive propositional formula, in the shapes Spot emits:
    `!a`, `!(a | b)`, `!a & !b`, and the De Morgan'd conjunction hazard `!a | !b` (from
    `!(a & b)`). Each returned clause is a joint hazard, violated when all its literals
    hold at once.
    """
    match node:
        case NotNode(operand=operand):
            return _dnf_clauses(operand)
        case AndNode(left=left, right=right):
            return _hazard_clauses(left) + _hazard_clauses(right)
        case OrNode(left=left, right=right):
            return [
                _merge_clauses(lc, rc)
                for lc in _hazard_clauses(left)
                for rc in _hazard_clauses(right)
            ]
        case _:
            raise ValueError(
                f"Expected the negation of a positive propositional formula, got {node!r}. "
                "The closure state is outside the reach-avoid grammar; extend the extractor "
                "or fix the formula sampler."
            )


def candidate_subgoals(node: LTLNode) -> tuple[Candidate, ...]:
    """First-step subgoal candidates of one closure state, deduplicated in discovery order.

    `true`/`false` states have none (terminal; shaping zeroes their potentials). Fallback
    branches -- those whose tail equals another disjunct of the state -- contribute none, so
    every candidate is a genuine way forward. Raises ValueError on states outside the grammar.
    """
    folded = constant_fold(node)
    if isinstance(folded, TrueNode | FalseNode):
        return ()
    disjuncts = _split_disjuncts(folded)
    merged: list[Candidate] = []
    for disjunct in disjuncts:
        merged += _disjunct_candidates(disjunct, disjuncts)
    if not merged:
        raise ValueError(
            f"Closure state {folded!r} yielded no candidates after excluding fallback "
            "branches; the state is outside the reach-avoid grammar or the fallback "
            "test is wrong."
        )
    return tuple(dict.fromkeys(merged))


def candidate_arrays(  # noqa: PLR0913
    closure: FormulaClosureGraph,
    propositions: tuple[str, ...],
    max_closure_states: int,
    max_candidates: int,
    max_reach_literals: int,
    max_avoid_clauses: int,
    max_avoid_literals: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-state candidate arrays for one closure, index-aligned with `closure.formula_graphs`.

    Returns ``(cand_reach, cand_avoid)`` of shapes
    ``(max_closure_states, max_candidates, max_reach_literals)`` and
    ``(max_closure_states, max_candidates, max_avoid_clauses, max_avoid_literals)``, int32,
    -1 padded (rows past the closure's states are all padding). Raises if any state exceeds
    the caps or names an unknown proposition -- truncation would silently change the shaping.
    """
    prop_index = {name: i for i, name in enumerate(propositions)}
    cand_reach = np.full(
        (max_closure_states, max_candidates, max_reach_literals), -1, dtype=np.int32
    )
    cand_avoid = np.full(
        (max_closure_states, max_candidates, max_avoid_clauses, max_avoid_literals),
        -1,
        dtype=np.int32,
    )

    states = closure.formula_graphs
    if len(states) > max_closure_states:
        raise ValueError(
            f"Closure of {closure.formula!r} has {len(states)} states, "
            f"exceeding max_closure_states={max_closure_states}."
        )
    for s, state in enumerate(states):
        candidates = candidate_subgoals(state)
        if len(candidates) > max_candidates:
            raise ValueError(
                f"State {state!r} of {closure.formula!r} has {len(candidates)} candidates, "
                f"exceeding max_candidates={max_candidates}; raise the cap."
            )
        for c, cand in enumerate(candidates):
            if len(cand.reach) > max_reach_literals:
                raise ValueError(
                    f"State {state!r} of {closure.formula!r} has a reach clause of "
                    f"{len(cand.reach)} literals, exceeding "
                    f"max_reach_literals={max_reach_literals}; raise the cap."
                )
            if len(cand.avoid) > max_avoid_clauses:
                raise ValueError(
                    f"State {state!r} of {closure.formula!r} has {len(cand.avoid)} avoid "
                    f"clauses, exceeding max_avoid_clauses={max_avoid_clauses}; raise the cap."
                )
            try:
                for r, lit in enumerate(cand.reach):
                    cand_reach[s, c, r] = prop_index[lit]
                for k, clause in enumerate(cand.avoid):
                    if len(clause) > max_avoid_literals:
                        raise ValueError(
                            f"State {state!r} of {closure.formula!r} has an avoid clause of "
                            f"{len(clause)} literals, exceeding "
                            f"max_avoid_literals={max_avoid_literals}; raise the cap."
                        )
                    for a, atom in enumerate(clause):
                        cand_avoid[s, c, k, a] = prop_index[atom]
            except KeyError as err:
                raise ValueError(
                    f"State {state!r} of {closure.formula!r} names proposition {err.args[0]!r}, "
                    f"which is not in the alphabet {propositions}."
                ) from err
    return cand_reach, cand_avoid
