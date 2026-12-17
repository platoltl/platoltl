"""Characterisation test for the bare ``GF a`` empty-sequence bug.

``LDBA.is_finite_specification()`` is an explicitly-documented *heuristic*: it calls a
specification finite when there is exactly one accepting SCC and that SCC is a single
bottom state. A bare ``GF a`` produces exactly that shape — one state, self-looping and
accepting — so it is misclassified as finite, ``compute_sequences`` sets ``num_loops = 0``,
and the state's only sequence comes back empty: zero reach-avoid steps. A policy handed
that formula has nothing to condition on, and nothing raises.

Nothing hits this today: every ``FG``/``GF`` eval formula in the repo is a conjunction
(``GF a & GF b``), which yields a multi-state LDBA and is classified correctly. But the
standard curriculum now trains reach-stay in *every* environment, and FG-shaped eval
formulas are being added, so a bare single-proposition recurrence is one formula-set edit
away from being live.

This test therefore pins the current, wrong behaviour rather than the desired one. If
it starts failing, the heuristic has been fixed or changed — assert the sequences are
non-empty instead, as the conjunctive contrast case below already does, and delete this
paragraph.
"""

import pytest

from platoltl.alg.common.reach_avoid.utils import path_search, preprocessing
from platoltl.ltl.automata.rabinizer import RABINIZER_PATH
from test.conftest import make_shipped_env

_env, _ = make_shipped_env("RGBZoneEnv")


def _sequences(formula: str):
    env = _env
    ldba = preprocessing._build_ldba(formula, env)
    return ldba, path_search.compute_sequences(ldba, num_loops=2)


@pytest.mark.skipif(
    not RABINIZER_PATH.exists(),
    reason=f"Rabinizer binary not found at {RABINIZER_PATH}",
)
def test_bare_gf_is_misclassified_as_finite_and_yields_no_sequences():
    a = _env.propositions[0]
    ldba, sequences = _sequences(f"GF {a}")

    assert ldba.is_finite_specification()  # the misclassification itself
    # One sequence is returned, and it has no steps in it — which is the whole failure:
    # a truthiness check on the sequence LIST would not notice.
    steps = [list(seq) for seq in sequences[ldba.initial_state]]
    assert steps == [[]], (
        f"bare GF now yields {steps} — the heuristic was fixed; see the module docstring"
    )


@pytest.mark.skipif(
    not RABINIZER_PATH.exists(),
    reason=f"Rabinizer binary not found at {RABINIZER_PATH}",
)
def test_conjunctive_gf_is_classified_correctly():
    """The contrast case, and the reason nothing currently breaks."""
    a, b = _env.propositions[:2]
    ldba, sequences = _sequences(f"GF {a} & GF {b}")

    assert not ldba.is_finite_specification()
    assert sequences[ldba.initial_state]
