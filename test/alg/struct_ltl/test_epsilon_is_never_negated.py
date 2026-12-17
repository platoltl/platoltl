"""The clause arrays mark an epsilon jump at `num_propositions`, never negated, never in avoid.

`StructLTLBackbone` embeds epsilon as an override on the proposition lookup, keyed on the
literal index being exactly `num_propositions`. That test is only correct if the sequence
builder marks epsilon in the same index space the array indexes -- and it did not: both the
assignment arrays (`reach`/`avoid`) and the clause arrays (`reach_clauses`) were written from a
single `epsilon_idx = len(assignments)`, so every epsilon clause carried the assignment-space
marker. Since `len(assignments) >= num_propositions + 1` always, the model's `== num_propositions`
was False there, the index clipped to the last proposition, and every epsilon step embedded as
the clause `_<pred>_<count-1>_` -- aliased onto a real literal, with the epsilon parameter never
read. It was silent: nothing is out of bounds, and the renderer tests `>= num_propositions`, so
ε displayed correctly the whole time.

Reach-stay is where epsilon comes from, and the standard curriculum's last two stages are the
stay stages, so this was live on the most-trained part of every run. These tests pin all three
halves of the encoding against real formulas: the marker's VALUE, that it is never negated, and
that it never reaches an avoid clause.
"""

import numpy as np
import pytest

from platoltl.alg.struct_ltl.reach_avoid.utils.preprocessing import preprocess_formulas
from test.conftest import make_shipped_env

# `F G` is the reach-stay shape whose LDBA takes an epsilon jump into the accepting component;
# the others cover a plain chained reach, an ordered until (whose LDBA emits negated-literal
# clauses), and a disjunction, so the sample exercises negation alongside epsilon.
FORMULAS = [
    "F G _pos_0_",
    "F (_pos_0_ & F G _pos_1_)",
    "(! _pos_1_ U (_pos_0_ & F _pos_1_))",
    "F (_pos_0_ | _pos_1_)",
]


@pytest.fixture(scope="module")
def seqs():
    env, _ = make_shipped_env("PosesEnv")
    _, batched = preprocess_formulas(FORMULAS, env)
    return env.alphabet, batched


def test_an_epsilon_reach_clause_is_marked_at_num_propositions(seqs):
    """The marker is the clause array's own one-past-the-end, not the assignments'."""
    alphabet, batched = seqs
    reach = np.asarray(batched.reach_clauses)
    assert (reach == alphabet.num_propositions).any(), (
        "no epsilon reach clause in the sample -- the rest of this file asserts nothing"
    )
    # Nothing above the marker. `len(assignments) > num_propositions` here, so this is what
    # rules out the assignment-space marker having been written instead.
    assert len(alphabet.assignments) > alphabet.num_propositions
    assert reach.max() == alphabet.num_propositions


def test_an_epsilon_reach_clause_is_never_marked_negated(seqs):
    alphabet, batched = seqs
    is_epsilon = np.asarray(batched.reach_clauses) == alphabet.num_propositions
    negated = np.asarray(batched.reach_negatives)
    assert not (is_epsilon & negated).any()


def test_the_epsilon_marker_never_reaches_an_avoid_clause(seqs):
    """ "Not-a-jump" is not something a clause can demand, so avoid is proposition-only."""
    alphabet, batched = seqs
    avoid = np.asarray(batched.avoid_clauses)
    assert not (avoid == alphabet.num_propositions).any()
    assert avoid.max() < alphabet.num_propositions


def test_an_epsilon_reach_clause_only_occupies_slot_zero(seqs):
    """The other half of the encoding: epsilon is a whole clause, never one literal among many."""
    alphabet, batched = seqs
    is_epsilon = np.asarray(batched.reach_clauses) == alphabet.num_propositions
    assert not is_epsilon[..., 1:].any()
