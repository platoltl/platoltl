"""Predicate-type weighting for vocabulary-based curricula.

Environments name their propositions ``_<type>_<index>_`` (``_has_2_``, ``_xy_0_``,
``_pos_7_``) or, for a singleton predicate, ``_<type>_`` (``_rad_``). The leading segment
is the *predicate type*, and it is the only structure a curriculum needs in order to bias
sampling towards or away from a family of propositions.

That bias is what replaces per-environment sampler code. FalloutWorld, for instance, used
to hand-partition its vocabulary into "mentions ``_rad_``" and "doesn't", building
separate reach and avoid formula lists so that radiation acted as a hazard. The same
distribution falls out of two weight tables — ``reach {loc: 1.0, rad: 0.2}`` and
``avoid {rad: 3.0, loc: 1.0}`` — applied to one shared vocabulary, as data rather than
code.

A table entry is the share of mass a predicate *type* gets, not the weight of each
proposition of that type. Sampling happens per proposition, so the entry is spread over
the type's instances by :func:`spread_over_instances` before any formula is weighted --
without that, an environment with six ``loc`` instances and one ``rad`` gives ``rad`` a
sixth of the share its entry names, and the table's numbers mean something that depends
on the alphabet's counts.

A formula's weight is the geometric mean of its literals' type weights, so weight is
scale-free in formula arity: a 3-way conjunction of cheap literals is not penalised
merely for being long, and one expensive literal cannot be diluted away by padding the
clause. Polarity picks the table: inside a *reach*, a positive literal is something you
must make true (reach table) while a negated one is something you must keep false (avoid
table); inside an *avoid* the two swap. So there is a single weighting function taking a
``(positive, negative)`` table pair, and each slot passes them in its own order.

Weight tables must be exhaustive over the types present in the environment. A missing
type raises rather than defaulting to 1.0: silently weighting an unlisted predicate at 1.0
is exactly how a hazard becomes an ordinary goal without anything failing.
"""

import math
import re
from collections import Counter
from collections.abc import Iterable, Mapping

from platoltl.ltl.logic.boolean_parser import (
    AndNode,
    BooleanNode,
    MultiAndNode,
    MultiOrNode,
    NotNode,
    OrNode,
    VarNode,
)

__all__ = [
    "predicate_type",
    "proposition_types",
    "validate_type_weights",
    "spread_over_instances",
    "formula_type_weight",
    "type_weight_fn",
]

_TYPE_RE = re.compile(r"^_([A-Za-z]+)_")


def predicate_type(proposition: str) -> str:
    """The predicate-type segment of a proposition name (``_has_2_`` → ``has``)."""
    match = _TYPE_RE.match(proposition)
    if match is None:
        raise ValueError(
            f"proposition {proposition!r} does not follow the _<type>_[<index>_] naming "
            "convention, so its predicate type cannot be determined"
        )
    return match.group(1)


def proposition_types(propositions: Iterable[str]) -> tuple[str, ...]:
    """The distinct predicate types present, in first-appearance order."""
    seen: dict[str, None] = {}
    for p in propositions:
        seen.setdefault(predicate_type(p), None)
    return tuple(seen)


def validate_type_weights(
    weights: Mapping[str, float], propositions: Iterable[str], label: str
) -> None:
    """Raise unless ``weights`` covers exactly the types present, all non-negative."""
    present = set(proposition_types(propositions))
    given = set(weights)
    if missing := present - given:
        raise ValueError(
            f"{label} predicate-type weights are missing {sorted(missing)}; every type "
            f"present ({sorted(present)}) must be weighted explicitly — an unlisted type "
            "silently defaulting to 1.0 is how a hazard turns back into an ordinary goal"
        )
    if extra := given - present:
        raise ValueError(
            f"{label} predicate-type weights name {sorted(extra)}, which this "
            f"environment has no propositions for (present: {sorted(present)})"
        )
    if bad := {t for t, w in weights.items() if w <= 0.0}:
        raise ValueError(
            f"{label} predicate-type weights must be positive; got non-positive for "
            f"{sorted(bad)}. Drop the type from the vocabulary instead of zero-weighting it"
        )


def spread_over_instances(
    weights: Mapping[str, float], propositions: Iterable[str]
) -> dict[str, float]:
    """Divide each type's weight by how many propositions carry that type.

    Turns a per-type share into the per-proposition weight the samplers draw with, so a table
    means the same thing at any alphabet counts. Types absent from ``propositions`` are dropped;
    callers validate coverage separately.
    """
    counts = Counter(predicate_type(p) for p in propositions)
    return {t: w / counts[t] for t, w in weights.items() if counts[t]}


def _literals(formula: BooleanNode, positive: bool = True) -> list[tuple[str, bool]]:
    """Flatten a formula to ``(proposition name, polarity)`` literals."""
    match formula:
        case VarNode():
            return [(formula.name, positive)]
        case NotNode():
            return _literals(formula.operand, not positive)
        case MultiAndNode() | MultiOrNode():
            return [lit for op in formula.operands for lit in _literals(op, positive)]
        case AndNode() | OrNode():
            return _literals(formula.left, positive) + _literals(
                formula.right, positive
            )
        case _:
            return []


def formula_type_weight(
    formula: BooleanNode,
    positive_weights: Mapping[str, float],
    negative_weights: Mapping[str, float],
) -> float:
    """Geometric mean of the formula's literal weights (1.0 if it has no literals)."""
    lits = _literals(formula)
    if not lits:
        return 1.0
    total = 0.0
    for name, is_positive in lits:
        table = positive_weights if is_positive else negative_weights
        total += math.log(table[predicate_type(name)])
    return math.exp(total / len(lits))


def type_weight_fn(
    positive_weights: Mapping[str, float], negative_weights: Mapping[str, float]
):
    """Curry :func:`formula_type_weight` into a one-argument weight function."""
    return lambda f: formula_type_weight(f, positive_weights, negative_weights)
