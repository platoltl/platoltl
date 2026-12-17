"""Sizing the alphabet to a formula set instead of to a declared count.

The two facts under test are easy to get subtly wrong in opposite directions: the count is
`max_index + 1` (not the number of distinct propositions mentioned, which would silently
renumber a set with a gap in it), and a predicate the set never mentions must appear with a `0`
rather than be omitted (`Alphabet` requires exact key coverage).

The source is chosen by `eval.alphabet`, which is a *choice about what is measured*, so the
default -- everywhere outside an eval config -- has to stay `declared`.
"""

import pytest
from omegaconf import OmegaConf

from platoltl.environments.predicates import (
    Alphabet,
    Domain,
    PredicateSpec,
    counts_from_formulas,
    proposition_name,
)
from platoltl.environments.registration import counts_for_formulas
from platoltl.utils.hydra_utils import make_env, resolve_alphabet_counts

_XY = Domain("xy", dim=2, low=-1.0, high=1.0, tol=0.2, margin=0.0, keepout=0.5)
_PREDICATES = (
    PredicateSpec("pos", (_XY,), cap=1),
    PredicateSpec("goal", (_XY,), cap=1),
)


def test_the_spelling_has_one_home():
    """`proposition_name` writes the atom and `counts_from_formulas` reads it back, so a change to
    one that did not reach the other would show up here."""
    alphabet = Alphabet(_PREDICATES, {"pos": 3, "goal": 2})
    assert alphabet.propositions == (
        "_pos_0_",
        "_pos_1_",
        "_pos_2_",
        "_goal_0_",
        "_goal_1_",
    )
    assert proposition_name("pos", 2) == "_pos_2_"
    formula = " & ".join(alphabet.propositions)
    assert counts_from_formulas(_PREDICATES, [formula]) == {"pos": 3, "goal": 2}


def test_the_count_is_max_index_plus_one_not_the_number_mentioned():
    """A set naming `_pos_0_` and `_pos_5_` needs SIX instances, four of them unnamed distractors:
    the index in the name is the instance's identity, so closing the gap would re-point the set."""
    counts = counts_from_formulas(_PREDICATES, ["F (_pos_0_ & F _pos_5_)"])
    # Not {"pos": 2}: `_pos_5_` must still be index 5 when the world is built.
    assert counts == {"pos": 6, "goal": 0}


def test_an_unmentioned_predicate_gets_an_explicit_zero():
    counts = counts_from_formulas(_PREDICATES, ["F _pos_0_"])
    assert counts == {"pos": 1, "goal": 0}
    # The zero has to be a present key, not an absent one: `Alphabet` rejects a partial mapping.
    assert Alphabet(_PREDICATES, counts).counts == (1, 0)


def test_counts_are_unioned_over_the_whole_set():
    counts = counts_from_formulas(
        _PREDICATES, ["F _pos_3_", "F _goal_1_", "(! _pos_1_ U _goal_0_)"]
    )
    assert counts == {"pos": 4, "goal": 2}


def test_negated_and_tightly_packed_atoms_are_still_found():
    counts = counts_from_formulas(_PREDICATES, ["(!_pos_2_&_goal_0_)|_pos_0_"])
    assert counts == {"pos": 3, "goal": 1}


def test_an_undeclared_predicate_is_rejected_here_rather_than_downstream():
    """Left to fail at derivation: the same typo otherwise surfaces as a missing key in an
    automaton's atom map, far from the formula that caused it."""
    with pytest.raises(ValueError, match="not a declared predicate"):
        counts_from_formulas(_PREDICATES, ["F _poss_0_"])


def test_no_formulas_means_every_count_is_zero():
    assert counts_from_formulas(_PREDICATES, []) == {"pos": 0, "goal": 0}


def test_it_reaches_a_real_environment_through_the_registry():
    """`counts_for_formulas` is the seam eval uses: the env CLASS declares the types, the formula
    set supplies the counts, and neither knows about the other."""
    assert counts_for_formulas("PosesEnv", ["F (_pos_0_ & F _pos_3_)"]) == {
        "pos": 4,
        "rot": 0,
    }


# ------------------------------------------------------------- choosing between the two sources


def _cfg(**extra):
    return OmegaConf.create(
        {"env": {"name": "PosesEnv", "alphabet_counts": {"pos": 6}}, **extra}
    )


def test_declared_is_the_default_so_training_is_unaffected():
    """`train.yaml` has no `eval` block at all, and must keep building the alphabet the curriculum
    on disk was sampled over."""
    counts, source = resolve_alphabet_counts(_cfg(formulas=["F _pos_0_"]), {})
    assert (counts, source) == ({"pos": 6}, "declared")


def test_formulas_mode_sizes_the_world_to_the_set():
    cfg = _cfg(formulas=["F (_pos_0_ & F _pos_2_)"], eval={"alphabet": "formulas"})
    counts, source = resolve_alphabet_counts(cfg, {})
    assert counts == {"pos": 3, "rot": 0}
    assert source == "derived from 1 formulas"


def test_declared_can_be_asked_for_explicitly():
    """The pin a baseline needs -- and it restates no number, so it cannot disagree with one."""
    cfg = _cfg(formulas=["F _pos_0_"], eval={"alphabet": "declared"})
    assert resolve_alphabet_counts(cfg, {})[0] == {"pos": 6}


def test_formulas_mode_without_a_formula_set_is_an_error():
    with pytest.raises(ValueError, match="selects no `formulas`"):
        resolve_alphabet_counts(_cfg(eval={"alphabet": "formulas"}), {})


def test_an_unknown_mode_is_rejected():
    cfg = _cfg(formulas=["F _pos_0_"], eval={"alphabet": "derive"})
    with pytest.raises(ValueError, match="must be 'declared' or 'formulas'"):
        resolve_alphabet_counts(cfg, {})


def test_make_env_builds_over_the_derived_alphabet():
    """End to end through the one env-construction seam: the environment really is smaller."""
    cfg = _cfg(formulas=["F (_pos_0_ & F _pos_1_)"], eval={"alphabet": "formulas"})
    env, _ = make_env(cfg)
    assert env.alphabet.counts_by_name == {"pos": 2, "rot": 0}
    assert env.propositions == ("_pos_0_", "_pos_1_")
