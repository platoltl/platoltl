"""The gated conjunction: staging a clause's persistent literals ahead of the rest.

Three properties carry it, and each is a way the gate could silently do harm rather than fail:

- The fallbacks. Gating applies only where a clause has literals on BOTH sides, and both
  degenerate cases matter. A clause with nothing persistent has nothing to stage; a wholly
  persistent one (bare ``has``) would be squeezed into ``[-1, -split]`` with its gradient scaled
  by ``(1 - split)`` -- penalising the single-literal task the staging exists to promote. Each
  must be the plain conjunction *exactly*, not approximately.
- Sign exactness. Positive iff the plain conjunction is, so ``H(rho)`` stays the label ``H(g)``
  is and the potential keeps agreeing with the automaton.
- The ordering. The head phase's range sits entirely at or below the tail phase's, meeting at
  ``-split``. This is the whole point of disjoint ordered slices: were both phases given the
  full range, satisfying the head would DROP the potential, deepening the parking equilibrium
  the gate is meant to remove.
"""

import jax.numpy as jnp
import pytest

from test.curriculum.test_sequence_robustness import _seq

# Proposition 0 is the persistent one, 1-3 are not: every clause below is built from that pair,
# so `rho[0]` is the head's robustness and `rho[1]` the tail's, with no aggregation in between.
PERSISTENT = jnp.array([True, False, False, False])
SPLIT = 0.5
GRID = (-1.0, -0.8, -0.1, 0.0, 0.1, 0.8, 1.0)


def _rho(head: float, tail: float):
    # Slots 2-3 are filler for the clauses that name a second non-persistent literal. Nonzero and
    # distinct on purpose: at 0.0 a head-empty clause's conjunction is 0, which `split * tail`
    # reproduces exactly, and the fallback it is meant to prove would pass without existing.
    return jnp.array([head, tail, 0.6, -0.7])


def _potential(seq, rho, split: float = SPLIT):
    """What the wrapper actually builds the shaping term from: the robustness capped at 0."""
    return jnp.minimum(seq.reach_robustness(rho, 0.0, 0.0, PERSISTENT, split), 0.0)


@pytest.mark.parametrize(
    ("name", "literals"),
    [
        # No persistent literal: `pos & rot`, nothing to stage.
        ("head_empty", [(1, False), (2, False)]),
        # Wholly persistent: bare `has`, the baseline every conjunction is measured against.
        ("tail_empty", [(0, False)]),
        # Padding only, which must stay the conjunction identity rather than becoming `split * 1`.
        ("padding_only", []),
    ],
)
@pytest.mark.parametrize("smoothing", [0.0, 0.5])
def test_degenerate_clauses_fall_back_to_the_plain_conjunction(
    name, literals, smoothing
) -> None:
    """Exactly, not approximately: a fallback that shifts these values is a regression in the
    tasks that already work."""
    seq = _seq(literals)
    rho = _rho(-0.3, 0.4)
    gated = seq.reach_robustness(rho, smoothing, 0.0, PERSISTENT, SPLIT)
    ungated = seq.reach_robustness(rho, smoothing, 0.0, None, SPLIT)
    assert gated == ungated, name


@pytest.mark.parametrize("smoothing", [0.0, 0.5])
def test_gating_never_moves_a_value_across_zero(smoothing) -> None:
    """Sign exactness over the full (head, tail) sign grid, for reach and avoid alike.

    Satisfaction is ``>= 0``, not ``> 0``: ``H(0) = 1`` is the invariant the labels are built on,
    and the grid includes exact zeros because that boundary is where the gate switches branches.
    """
    reach = _seq([(0, False), (1, False)])
    avoid = _seq([], avoid=[[(0, False), (1, False)]])
    for head in GRID:
        for tail in GRID:
            rho = _rho(head, tail)
            plain_holds = min(head, tail) >= 0
            for seq, name in ((reach, "reach"), (avoid, "avoid")):
                method = getattr(seq, f"{name}_robustness")
                value = method(rho, smoothing, smoothing, PERSISTENT, SPLIT)
                assert (value >= 0) == plain_holds, (name, head, tail)


@pytest.mark.parametrize("smoothing", [0.0, 0.5])
def test_a_satisfied_clause_is_the_plain_conjunction_at_full_range(smoothing) -> None:
    """Once every literal holds there is nothing left to stage, so the gate steps out of the way.

    Inert as the shaping potential stands -- the wrapper caps the robustness at 0, so no satisfied
    value reaches the reward either way. It is the operator's contract that is at stake: a clause
    reports its own robustness, and `split * tail` would report a satisfied clause at a fraction
    of it, correct only because a distant caller happens to throw the number away.
    """
    seq = _seq([(0, False), (1, False)])
    for head in (0.0, 0.1, 0.8, 1.0):
        for tail in (0.0, 0.1, 0.8, 1.0):
            rho = _rho(head, tail)
            gated = seq.reach_robustness(rho, smoothing, 0.0, PERSISTENT, SPLIT)
            ungated = seq.reach_robustness(rho, smoothing, 0.0, None, SPLIT)
            assert gated == ungated, (head, tail)


def test_a_negated_literal_is_staged_by_its_predicate_not_its_sign() -> None:
    """Polarity-blind: the group a literal joins is its predicate's, whichever side of
    the clause it sits on."""
    rho = _rho(0.2, 0.4)
    # `has & ~pos`: the negated literal is the non-persistent one, so it lands in the tail like
    # any other, and the tail phase reports split * -rho[1].
    positive_head = _seq([(0, False), (1, True)])
    assert positive_head.reach_robustness(
        rho, 0.0, 0.0, PERSISTENT, SPLIT
    ) == pytest.approx(SPLIT * -0.4)
    # `~has & pos`: the NEGATED literal is the persistent one. Sign-blindness means it still heads
    # the clause -- head = -rho[0] = -0.2, so the head phase owns the value. Key on the sign
    # instead and this clause has no head at all, falling back to the plain conjunction (-0.2).
    negated_head = _seq([(0, True), (1, False)])
    assert negated_head.reach_robustness(
        rho, 0.0, 0.0, PERSISTENT, SPLIT
    ) == pytest.approx(-SPLIT + (1.0 - SPLIT) * -0.2)


@pytest.mark.parametrize("split", [0.25, 0.5, 0.75])
def test_the_phases_are_ordered_and_meet_at_minus_split(split) -> None:
    """sup{head-phase} == inf{tail-phase} == -split, so completing the head never drops the
    potential."""
    seq = _seq([(0, False), (1, False)])
    head_phase = [
        _potential(seq, _rho(h, t), split) for h in GRID if h < 0 for t in GRID
    ]
    tail_phase = [
        _potential(seq, _rho(h, t), split) for h in GRID if h >= 0 for t in GRID
    ]
    assert max(head_phase) <= min(tail_phase)
    assert min(tail_phase) == pytest.approx(-split)  # attained at tail == -1
    assert min(head_phase) == pytest.approx(-1.0)  # the head still owns the floor
    assert max(tail_phase) == pytest.approx(0.0)
    # -split is the head phase's supremum, not just an upper bound: the two ranges abut, so the
    # gate adds no step of its own at the moment the head is satisfied.
    assert _potential(seq, _rho(-1e-6, -1.0), split) == pytest.approx(-split, abs=1e-5)
