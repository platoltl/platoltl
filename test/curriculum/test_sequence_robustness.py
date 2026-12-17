"""Sequence-level robustness: the clause aggregation the shaping potentials are built from.

Three properties carry the design:

- Sign exactness. The aggregate is positive iff the condition holds under ``rho``'s signs.
  Smoothing must never move a value across zero, or the potential disagrees with the automaton.
- The bounded identities. An empty or padded reach conjunction is ``+1``, an empty avoid
  disjunction is ``-1``. Both finite: a telescoping potential difference turns an infinity into a
  NaN.
- The avoid sign. ``avoid_robustness`` is the robustness of the hazard, positive inside it. The
  wrapper negates once, at the reward; a second negation here is silent and inverts shaping.
"""

import jax.numpy as jnp
import pytest

from platoltl.alg.struct_ltl.reach_avoid.jax_clause_reach_avoid_sequence import (
    JaxClauseReachAvoidSequence,
)

NUM_PROPS = 4
EPSILON = (
    NUM_PROPS  # the proposition-space epsilon marker is one past the last proposition
)


def _seq(reach, avoid=(), *, next_reach=(), width=3):
    """A two-step sequence whose current step demands `reach` and forbids the clauses in `avoid`.

    Literals are ``(proposition_index, negated)``; `reach` may instead be the bare marker
    ``EPSILON``. Only the arrays the robustness methods read are populated.
    """

    def fill(literals):
        idx = [-1] * width
        neg = [False] * width
        for j, (p, n) in enumerate(literals):
            idx[j], neg[j] = p, n
        return idx, neg

    if reach == EPSILON:
        reach_idx, reach_neg = [EPSILON] + [-1] * (width - 1), [False] * width
    else:
        reach_idx, reach_neg = fill(reach)
    next_idx, next_neg = fill(next_reach)

    max_clauses = max(len(avoid), 1)
    avoid_idx, avoid_neg = [], []
    for c in range(max_clauses):
        i, n = fill(avoid[c] if c < len(avoid) else ())
        avoid_idx.append(i)
        avoid_neg.append(n)
    empty_idx = [[-1] * width for _ in range(max_clauses)]
    empty_neg = [[False] * width for _ in range(max_clauses)]

    return JaxClauseReachAvoidSequence(
        reach=jnp.zeros((2, 1), dtype=jnp.int32),
        avoid=jnp.zeros((2, 1), dtype=jnp.int32),
        reach_clauses=jnp.array([reach_idx, next_idx], dtype=jnp.int32),
        reach_negatives=jnp.array([reach_neg, next_neg]),
        avoid_clauses=jnp.array([avoid_idx, empty_idx], dtype=jnp.int32),
        avoid_negatives=jnp.array([avoid_neg, empty_neg]),
        num_avoid_clauses=jnp.array([len(avoid), 0], dtype=jnp.int32),
    )


RHO = jnp.array([0.5, -0.25, -0.75, 0.1])


def test_reach_is_the_conjunction_over_literals() -> None:
    seq = _seq([(0, False), (2, False)])
    assert seq.reach_robustness(RHO) == pytest.approx(-0.75)


def test_reach_negated_literal_flips_its_sign() -> None:
    seq = _seq([(2, True)])
    assert seq.reach_robustness(RHO) == pytest.approx(0.75)


def test_reach_padding_is_the_conjunction_identity() -> None:
    """Padding slots must not drag the minimum down: one literal reads as itself."""
    assert _seq([(0, False)]).reach_robustness(RHO) == pytest.approx(0.5)


def test_epsilon_reach_reads_the_step_it_jumps_to() -> None:
    seq = _seq(EPSILON, next_reach=[(1, False)])
    assert seq.reach_robustness(RHO) == pytest.approx(-0.25)


def test_avoid_is_the_hazard_robustness_not_its_negation() -> None:
    """Positive inside the hazard. The wrapper negates once; a second negation here is silent."""
    seq = _seq([(0, False)], avoid=[[(0, False)]])
    assert seq.avoid_robustness(RHO) == pytest.approx(0.5)


def test_avoid_disjunction_takes_the_worst_hazard() -> None:
    seq = _seq([(0, False)], avoid=[[(1, False)], [(3, False)]])
    assert seq.avoid_robustness(RHO) == pytest.approx(0.1)


def test_no_avoid_clause_is_maximally_safe_and_finite() -> None:
    value = _seq([(0, False)]).avoid_robustness(RHO)
    assert value == pytest.approx(-1.0)
    assert jnp.isfinite(value)


@pytest.mark.parametrize("smoothing", [0.0, 0.5, 1.0])
def test_smoothing_never_moves_a_value_across_zero(smoothing) -> None:
    """Sign exactness under blending, over every sign pattern of a two-literal clause."""
    for a in (-0.8, -0.1, 0.1, 0.8):
        for b in (-0.8, -0.1, 0.1, 0.8):
            rho = jnp.array([a, b, 0.0, 0.0])
            seq = _seq([(0, False), (1, False)], avoid=[[(0, False)], [(1, False)]])
            assert (seq.reach_robustness(rho, smoothing, smoothing) > 0) == (
                min(a, b) > 0
            )
            assert (seq.avoid_robustness(rho, smoothing, smoothing) > 0) == (
                max(a, b) > 0
            )


def test_zero_smoothing_is_the_hard_min_and_max() -> None:
    seq = _seq([(0, False), (1, False)], avoid=[[(0, False)], [(1, False)]])
    assert seq.reach_robustness(RHO, 0.0, 0.0) == pytest.approx(-0.25)
    assert seq.avoid_robustness(RHO, 0.0, 0.0) == pytest.approx(0.5)


def test_smoothing_is_bounded_and_moves_with_every_violated_literal() -> None:
    """The reason smoothing exists: a second violated literal improving must be visible."""
    worse = _seq([(0, True), (1, False)])  # signed literals -0.5 and -0.25
    better = _seq([(0, True), (3, False)])  # signed literals -0.5 and +0.1
    a = worse.reach_robustness(RHO, 0.5, 0.5)
    b = better.reach_robustness(RHO, 0.5, 0.5)
    assert a < b < 0.0
    assert a >= -1.0
