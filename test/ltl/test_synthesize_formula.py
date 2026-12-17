"""synthesize_formula's two backends must agree.

The espresso backend (default) must agree with the SOPform (Quine-McCluskey) backend:
both guarantee minimum-cardinality DNF, so they must always match in clause count and be
semantically identical over the universe. On the structured, mutually-exclusive-within-type
universes this project actually uses, they match exactly (clause-for-clause).
"""

import importlib
import random

import pytest

from platoltl.ltl.logic import utils
from platoltl.ltl.logic.assignment import Assignment
from platoltl.ltl.logic.utils import formula_to_clauses

POS = [f"pos_{i}" for i in range(4)]
ROT = [f"rot_{i}" for i in range(4)]
PROPS = tuple(sorted(POS + ROT))


def make(names: set[str]) -> Assignment:
    return Assignment(frozenset(names))


def cross_type_universe() -> list[Assignment]:
    """Mirrors PosesEnv: empty + singletons + cross-type pairs, NO same-type pairs."""
    u = [make(set())]
    u += [make({p}) for p in POS + ROT]
    u += [make({p, r}) for p in POS for r in ROT]
    return u


def clset(node) -> frozenset:
    return frozenset((c.pos, c.neg) for c in formula_to_clauses(node))


def sat(node, universe) -> set:
    return {a for a in universe if node.eval(a)}


@pytest.mark.slow
def test_espresso_correct_and_min_cardinality_matches_sopform():
    universe = cross_type_universe()
    possible = frozenset(universe)
    rng = random.Random(0)
    for _ in range(200):
        k = rng.randint(0, len(universe))
        target = frozenset(rng.sample(universe, k))
        esp = utils._synthesize_espresso(target, possible, PROPS)
        sop = utils._synthesize_sopform(target, possible, PROPS)
        # espresso is correct: true exactly on the target over the universe
        assert sat(esp, universe) == set(target)
        # both backends are semantically identical over the universe
        assert sat(esp, universe) == sat(sop, universe)
        # both guarantee minimum cardinality -> identical clause count
        assert len(formula_to_clauses(esp)) == len(formula_to_clauses(sop))


def test_espresso_single_literal_via_dontcares():
    # target = "pos_0 holds" -> minimal clause is the bare literal pos_0, NOT pos_0
    # anded with the negations of every other proposition (those are don't-cares).
    universe = cross_type_universe()
    possible = frozenset(universe)
    target = frozenset(a for a in universe if "pos_0" in a)
    esp = utils._synthesize_espresso(target, possible, PROPS)
    assert clset(esp) == frozenset({(frozenset({"pos_0"}), frozenset())})
    assert clset(esp) == clset(utils._synthesize_sopform(target, possible, PROPS))


def test_espresso_and_of_nots_avoid_set():
    # An avoid/safe set: stay out of {pos_2,pos_3,rot_2,rot_3} AND out of pos_1&rot_1.
    # Its minimal DNF is a conjunction-of-negations split into two terms (the carved-out
    # pos_1&rot_1 pair forces a 2-term DNF). Espresso must match SOPform exactly here.
    universe = cross_type_universe()
    possible = frozenset(universe)
    bad = {"pos_2", "pos_3", "rot_2", "rot_3"}
    target = frozenset(
        a for a in universe if not (set(a) & bad) and set(a) != {"pos_1", "rot_1"}
    )
    esp = utils._synthesize_espresso(target, possible, PROPS)
    sop = utils._synthesize_sopform(target, possible, PROPS)
    assert sat(esp, universe) == set(target)
    assert clset(esp) == clset(sop)
    # the shape is all-negative product terms (no positive literals)
    assert all(not pos for pos, _ in clset(esp))


def test_default_backend_is_espresso():
    assert utils._SYNTHESIS_BACKEND == "espresso"
    universe = cross_type_universe()
    possible = frozenset(universe)
    target = frozenset(a for a in universe if "pos_0" in a)
    via_public = utils.synthesize_formula(target, possible, PROPS)
    assert clset(via_public) == clset(
        utils._synthesize_espresso(target, possible, PROPS)
    )


def test_backend_toggle_selects_sopform(monkeypatch):
    monkeypatch.setenv("PLATOLTL_SYNTHESIS_BACKEND", "sopform")
    importlib.reload(utils)
    try:
        assert utils._SYNTHESIS_BACKEND == "sopform"
        universe = cross_type_universe()
        possible = frozenset(universe)
        target = frozenset(a for a in universe if "pos_0" in a)
        pub = utils.synthesize_formula(target, possible, PROPS)
        sop = utils._synthesize_sopform(target, possible, PROPS)
        assert clset(pub) == clset(sop)
    finally:
        monkeypatch.delenv("PLATOLTL_SYNTHESIS_BACKEND", raising=False)
        importlib.reload(utils)


def test_invalid_backend_raises(monkeypatch):
    monkeypatch.setenv("PLATOLTL_SYNTHESIS_BACKEND", "bogus")
    with pytest.raises(ValueError, match="PLATOLTL_SYNTHESIS_BACKEND"):
        importlib.reload(utils)
    monkeypatch.delenv("PLATOLTL_SYNTHESIS_BACKEND", raising=False)
    importlib.reload(utils)
