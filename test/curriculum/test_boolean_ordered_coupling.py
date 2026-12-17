"""BooleanReachAvoidSampler's ordered-visit coupling.

The coupling reproduces the depth-2 structure the eval LDBA emits for ordered
single-prop targets, built directly from the sampled base chain ``[b_0, …, b_{d-1}]``::

    reach_k = b_k ∧ ¬b_{k+1}          (the negated literal is the NEXT subgoal)
    avoid_k = b_{k+1} ∧ ¬b_k          (the reverse-polarity parking barrier, U-family)

The reach's negated literal must equal the next reach's positive target, and the barrier must be
the next target conjoined with the negation of the current one — never its bare complement, which
forbids the all-false cold-start state and makes coupled subgoals infeasible from step 0.
"""

import jax

from platoltl.alg.common.samplers.utils.formula_cache import FormulaCache
from platoltl.alg.struct_ltl.samplers.boolean_samplers import (
    BooleanReachAvoidSampler,
    OrderedVisitCoupling,
)
from test.conftest import make_shipped_env

_env, _ = make_shipped_env("PosesEnv")
_props = list(_env.propositions)
_assigns = tuple(_env.assignments)
# single-prop reach vocabulary so a "reach target" is a single proposition
_cache = FormulaCache(_props, _assigns, disj_pure_length=1, disj_mixed_length=1)


def _make_sampler(*, avoid_barrier: bool) -> BooleanReachAvoidSampler:
    return BooleanReachAvoidSampler(
        depth=2,
        reach_formulas=_cache.props,
        avoid_formulas=[],
        avoid_prob=0.0,
        alphabet=_env.alphabet,
        max_length=8,
        max_clauses=4,
        coupling=OrderedVisitCoupling(
            prob=1.0, reach_lookahead=1, avoid_barrier=avoid_barrier
        ),
    )


def _split(idx_row, neg_row) -> tuple[set[int], set[int]]:
    """Decode one clause row into (positive prop indices, negated prop indices).

    ``idx_row`` and ``neg_row`` are parallel: a slot holds a prop index (>=0, else
    padding) and ``neg_row`` flags whether that literal is negated.
    """
    pos, neg = set(), set()
    for raw_idx, is_neg in zip(idx_row.tolist(), neg_row.tolist(), strict=True):
        idx = int(raw_idx)
        if idx < 0:
            continue
        (neg if bool(is_neg) else pos).add(idx)
    return pos, neg


def test_coupled_reach_negates_next_target():
    """reach_0's negated literal is exactly reach_1's positive target (cur ∧ ¬next)."""
    sampler = _make_sampler(avoid_barrier=False)
    key = jax.random.key(0)
    for _ in range(64):
        key, sk = jax.random.split(key)
        js = sampler.sample(sk).seq

        reach0_pos, reach0_neg = _split(js.reach_clauses[0], js.reach_negatives[0])
        reach1_pos, _ = _split(js.reach_clauses[1], js.reach_negatives[1])

        # cur ∧ ¬next: one positive (cur), one negated literal equal to next's target.
        assert len(reach0_pos) == 1
        assert reach0_neg == reach1_pos
        assert reach0_pos != reach1_pos  # distinct consecutive targets

        # F-family coupling: no avoid at step 0.
        assert int(js.num_avoid_clauses[0]) == 0


def test_coupled_barrier_is_next_and_not_current():
    """avoid_0 = next ∧ ¬cur: positive = reach_1 target, negated = reach_0 target.

    Because the barrier's positive literal is the next target, it requires that target
    to HOLD and so never forbids the all-false cold-start state — feasible from step 0
    (the failure mode of the prior ``¬next`` sign bug, which forbade the complement).
    """
    sampler = _make_sampler(avoid_barrier=True)
    key = jax.random.key(1)
    saw_barrier = False
    for _ in range(64):
        key, sk = jax.random.split(key)
        js = sampler.sample(sk).seq

        reach0_pos, _ = _split(js.reach_clauses[0], js.reach_negatives[0])
        reach1_pos, _ = _split(js.reach_clauses[1], js.reach_negatives[1])
        avoid0_pos, avoid0_neg = _split(
            js.avoid_clauses[0, 0], js.avoid_negatives[0, 0]
        )

        if int(js.num_avoid_clauses[0]) > 0:
            saw_barrier = True
            assert avoid0_pos == reach1_pos  # positive literal = next target
            assert avoid0_neg == reach0_pos  # negated literal = current target

    assert saw_barrier, "expected the U-family barrier on every coupled depth-2 sample"
