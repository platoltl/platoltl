"""Progression consistency of `compute_sequences` banks, and the `avoid_sets` modes.

Under the default `"regressions"` mode the plan set must be closed under its own progression:
an avoid attached under the initial state's context (a transition regressing back along the
flown path) must survive into the bank of the state the agent progresses to — that is where
the avoid starts to bind. States on no initial path (reachable only by violating a flown
avoid) must still get a usable bank. `"sinks"` roots each state's search at itself, and
`"all"` widens every leg's avoid set to all off-plan siblings.
"""

import pytest

from platoltl.alg.common.reach_avoid.utils import path_search, preprocessing
from platoltl.ltl.automata import LDBA
from platoltl.ltl.automata.rabinizer import RABINIZER_PATH
from test.conftest import make_shipped_env

_env, _ = make_shipped_env("RGBZoneEnv")

requires_rabinizer = pytest.mark.skipif(
    not RABINIZER_PATH.exists(),
    reason=f"Rabinizer binary not found at {RABINIZER_PATH}",
)


_REGRESSION_FORMULA = "F (_at_0_ & (!_at_1_ U _at_2_)) & F _at_3_"


def _sequences(formula: str, avoid_sets: path_search.AvoidSets = "regressions"):
    ldba = preprocessing._build_ldba(formula, _env)
    return ldba, path_search.compute_sequences(ldba, num_loops=2, avoid_sets=avoid_sets)


def _progressed(ldba, assignment):
    """The state the initial state transitions to on `assignment`."""
    return next(
        t.target
        for t in ldba.state_to_transitions[ldba.initial_state]
        if not t.is_epsilon() and assignment in t.valid_assignments
    )


def _only(prop: str):
    """The assignment in which exactly `prop` holds."""
    return next(a for a in _env.assignments if set(a) == {prop})


@requires_rabinizer
def test_regression_guard_survives_progression():
    # After banking at0, the pending `!at1 U at2` makes a bare at1 regress the automaton —
    # the edge back to the initial state closes a non-accepting cycle, so the initial state's
    # sequences carry `avoid {at1}` on this leg. The progressed state's own bank must keep
    # that guard on every plan's first step, not re-derive the edge as live.
    ldba, seqs = _sequences(_REGRESSION_FORMULA)
    at0, at1 = _only("_at_0_"), _only("_at_1_")
    progressed = _progressed(ldba, at0)

    assert seqs[progressed], "the progressed state lost its bank entirely"
    for seq in seqs[progressed]:
        reach, avoid = seq[0]
        assert at1 not in reach, f"a plan opens by reaching the regression: {list(seq)}"
        assert at1 in avoid, f"first step does not guard the regression: {list(seq)}"


@requires_rabinizer
def test_sinks_mode_roots_each_state_at_itself():
    # Rooted at the progressed state with empty context, the regression edge no longer closes
    # a cycle, so the progressed plans open unguarded against it. The initial state's bank is
    # the root search either way.
    ldba, seqs = _sequences(_REGRESSION_FORMULA, avoid_sets="sinks")
    _, default_seqs = _sequences(_REGRESSION_FORMULA)
    at0, at1 = _only("_at_0_"), _only("_at_1_")
    progressed = _progressed(ldba, at0)

    assert seqs[ldba.initial_state] == default_seqs[ldba.initial_state]
    assert seqs[progressed], "the progressed state lost its bank entirely"
    for seq in seqs[progressed]:
        assert at1 not in seq[0][1], f"first step guards the regression: {list(seq)}"


@requires_rabinizer
def test_all_mode_widens_avoid_sets_to_off_plan_siblings():
    # Same plans as the default mode, but every leg's avoid set must cover the default one,
    # never overlap its own reach, and somewhere grow strictly (an off-plan sibling that is
    # neither fatal nor regressive, e.g. banking at3 early on the at0-first plan).
    ldba, seqs = _sequences(_REGRESSION_FORMULA, avoid_sets="all")
    _, default_seqs = _sequences(_REGRESSION_FORMULA)

    grew = False
    for state in ldba.states:
        assert len(seqs.get(state, [])) == len(default_seqs.get(state, []))
        for seq, default_seq in zip(
            seqs.get(state, []), default_seqs.get(state, []), strict=True
        ):
            for (reach, avoid), (default_reach, default_avoid) in zip(
                seq, default_seq, strict=True
            ):
                assert reach == default_reach
                assert default_avoid <= avoid
                if reach is not path_search.EPSILON:
                    assert not reach & avoid
                grew = grew or default_avoid < avoid
    assert grew, "'all' never widened an avoid set beyond the default mode"


def test_unknown_avoid_sets_mode_is_rejected():
    with pytest.raises(ValueError, match="avoid_sets"):
        path_search.compute_sequences(LDBA(propositions=set()), avoid_sets="everything")


@requires_rabinizer
def test_slip_recovery_states_keep_a_bank():
    # `!(at0|at1) U (at2 & F at3)`: violating the until leaves states no compliant plan passes
    # through. Those states must still offer sequences (recovery), and terminal/sink states
    # stay empty-banked as before.
    ldba, seqs = _sequences("!(_at_0_ | _at_1_) U (_at_2_ & F _at_3_)")
    for state in ldba.states:
        if state not in ldba.state_to_scc:
            continue
        scc = ldba.state_to_scc[state]
        if scc.bottom and not scc.accepting:
            assert seqs[state] == []
        else:
            assert seqs[state], f"live state {state} has no sequences"
