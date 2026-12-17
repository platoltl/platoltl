"""The standard curriculum's data plumbing: weights, vocabularies, and the ladder shape.

Three things here are silent-correctness hazards rather than crash risks, which is why
they get their own tests:

1. Per-formula weights are a parallel array. ``_filter_groups`` runs per *sample*, so a
   filtered vocabulary must carry its weights through the same filter — keeping the unfiltered
   array reweights the formulas by an arbitrary permutation, with no exception and no
   wrong-looking formula anywhere.
2. A missing predicate-type weight must raise. Defaulting an unlisted type to 1.0 turns
   FalloutWorld's ``_rad_`` into an ordinary goal.
3. The realised marginals are what matters, not the declared weights. Group weights,
   per-formula type weights and the ``_filter_groups`` satisfiability filter compose, so
   the only honest check of "``_rad_`` is a hazard, not a goal" is to sample goals and
   count where ``_rad_`` actually lands.
"""

import math
from typing import override

import jax
import jax.numpy as jnp
import pytest

from platoltl.alg.common.samplers.boolean_reach_avoid_base import (
    VocabGroup,
    _filter_groups,
    _sample_from_groups,
    _to_formula_groups,
)
from platoltl.alg.common.samplers.pred_inst_curriculum import (
    PredInstCurriculumStage,
    PredInstMultiRandomStage,
)
from platoltl.alg.common.samplers.utils import standard_curriculum
from platoltl.alg.common.samplers.utils.predicate_types import (
    formula_type_weight,
    predicate_type,
    proposition_types,
    type_weight_fn,
    validate_type_weights,
)
from platoltl.alg.common.samplers.utils.standard_curriculum import (
    _NUM_STAGES,
    CurriculumSpec,
)
from platoltl.alg.struct_ltl.samplers.boolean_samplers import BooleanReachStaySampler
from platoltl.ltl.logic.boolean_parser import MultiAndNode, MultiOrNode, NotNode, VarNode
from test.conftest import make_shipped_env

_A, _B, _C = VarNode("_x_0_"), VarNode("_x_1_"), VarNode("_y_0_")


class _DummySampler:
    """Stands in for the pred-inst and reset samplers, which building stages does not call."""


# --------------------------------------------------------------------------- weights


def test_predicate_type_parses_indexed_and_singleton_names():
    assert predicate_type("_has_2_") == "has"
    assert predicate_type("_rad_") == "rad"
    assert proposition_types(["_loc_0_", "_rad_", "_loc_1_"]) == ("loc", "rad")
    with pytest.raises(ValueError, match="naming convention"):
        predicate_type("rad")


def test_type_weights_must_be_exhaustive_and_positive():
    props = ["_loc_0_", "_rad_"]
    validate_type_weights({"loc": 1.0, "rad": 0.2}, props, "reach")

    # The load-bearing case: an unlisted type must NOT silently default to 1.0.
    with pytest.raises(ValueError, match=r"missing \['rad'\]"):
        validate_type_weights({"loc": 1.0}, props, "reach")
    with pytest.raises(ValueError, match="no propositions for"):
        validate_type_weights({"loc": 1.0, "rad": 0.2, "xy": 1.0}, props, "reach")
    with pytest.raises(ValueError, match="must be positive"):
        validate_type_weights({"loc": 1.0, "rad": 0.0}, props, "reach")


def test_formula_weight_is_the_geometric_mean_and_is_polarity_aware():
    pos = {"x": 4.0, "y": 1.0}
    neg = {"x": 0.25, "y": 1.0}

    # Scale-free in arity: padding a clause with same-weight literals doesn't dilute it.
    assert formula_type_weight(_A, pos, neg) == pytest.approx(4.0)
    assert formula_type_weight(MultiAndNode([_A, _B]), pos, neg) == pytest.approx(4.0)
    # Geometric, not arithmetic: sqrt(4 * 1) = 2, whereas the mean would be 2.5.
    assert formula_type_weight(MultiAndNode([_A, _C]), pos, neg) == pytest.approx(2.0)
    # A negated literal is scored against the *opposite* slot's table.
    assert formula_type_weight(NotNode(_A), pos, neg) == pytest.approx(0.25)
    assert type_weight_fn(pos, neg)(_A) == formula_type_weight(_A, pos, neg)


# ------------------------------------------------------------------ vocabulary groups


def test_vocab_group_rejects_a_weight_array_of_the_wrong_length():
    with pytest.raises(ValueError):
        VocabGroup(formulas=(_A, _B), formula_weights=(1.0,))


def test_empty_groups_are_dropped_and_group_weights_renormalise():
    groups, group_weights, formula_weights = _to_formula_groups(
        [
            VocabGroup(formulas=(_A,), weight=1.0),
            VocabGroup(formulas=(), weight=3.0),  # unsatisfiable in this env
            VocabGroup(formulas=(_B,), weight=1.0),
        ]
    )
    assert groups == ((_A,), (_B,))
    assert group_weights == pytest.approx((0.5, 0.5))
    assert formula_weights == ((), ())


def test_filter_groups_keeps_per_formula_weights_aligned():
    """The lockstep guard: weights must follow their formulas through the filter."""
    vocab = _to_formula_groups(
        [
            VocabGroup(formulas=(_A, _B, _C), formula_weights=(1.0, 2.0, 3.0)),
            VocabGroup(formulas=(_A,), formula_weights=(9.0,)),
        ]
    )
    groups, _, formula_weights = _filter_groups(vocab, keep=lambda f: f is not _B)

    assert groups == ((_A, _C), (_A,))
    assert formula_weights == ((1.0, 3.0), (9.0,))


def test_filter_groups_drops_emptied_groups_and_renormalises():
    vocab = _to_formula_groups(
        [
            VocabGroup(formulas=(_A, _B), weight=1.0, formula_weights=(1.0, 2.0)),
            VocabGroup(formulas=(_C,), weight=3.0, formula_weights=(5.0,)),
        ]
    )
    groups, group_weights, formula_weights = _filter_groups(
        vocab, keep=lambda f: f is not _C
    )

    assert groups == ((_A, _B),)
    assert group_weights == pytest.approx((1.0,))
    assert formula_weights == ((1.0, 2.0),)


def test_per_formula_weights_bias_the_draw():
    vocab = _to_formula_groups(
        [VocabGroup(formulas=(_A, _B), formula_weights=(99.0, 1.0))]
    )
    key = jax.random.key(0)
    drawn = []
    for _ in range(200):
        key, formula = _sample_from_groups(key, vocab)
        drawn.append(formula)

    assert drawn.count(_A) > drawn.count(_B) * 10


# ------------------------------------------------------------------------ ladder shape


def test_spec_pins_one_threshold_per_non_terminal_stage():
    assert len(CurriculumSpec().thresholds) == _NUM_STAGES - 1
    with pytest.raises(ValueError, match="thresholds must have"):
        CurriculumSpec(thresholds=(0.95,) * _NUM_STAGES)
    with pytest.raises(ValueError, match="coupled_share"):
        CurriculumSpec(coupled_share=1.0)


def _ladder(*, reach_avoid_only: bool):
    """``(stage, num_samples)`` pairs over a shipped alphabet; the samplers go unexercised."""
    env, _ = make_shipped_env("RGBZoneEnv")
    return standard_curriculum.stage_configs(
        pred_inst_sampler=_DummySampler(),
        reset_sampler=_DummySampler(),
        alg="struct_ltl",
        alphabet=env.alphabet,
        spec=CurriculumSpec(),
        reach_avoid_only=reach_avoid_only,
    )


def _has_reach_stay(stage) -> bool:
    branches = stage.stages if isinstance(stage, PredInstMultiRandomStage) else [stage]
    return any(isinstance(b.goal_sampler, BooleanReachStaySampler) for b in branches)


def test_reach_avoid_only_ends_the_ladder_at_stage_five():
    full, reach_avoid = _ladder(reach_avoid_only=False), _ladder(reach_avoid_only=True)
    assert len(full) == _NUM_STAGES
    assert len(reach_avoid) == 5

    # Stage 5 is terminal and carries the final stage's sample count, so the ladder ends on
    # the distribution the policy spends most of training on.
    spec = CurriculumSpec()
    assert reach_avoid[-1][0].threshold == full[-1][0].threshold  # terminal, i.e. inf
    assert reach_avoid[-1][1] == spec.base_samples * spec.final_samples_factor
    assert full[-1][1] == reach_avoid[-1][1]
    # ...and stage 5 was not terminal in the full ladder, so this is the flag's doing.
    assert full[4][0].threshold != full[-1][0].threshold


class _ConstantStage(PredInstCurriculumStage):
    @override
    def sample(self, key):
        return jnp.zeros(()), jnp.zeros(())


@pytest.mark.parametrize(
    "stages_to_include,expected",
    [
        (None, (0.5, 0.7, math.inf)),
        ([1, 2], (0.5, math.inf)),
        ([1, 3], (0.5, math.inf)),
        ([2], (math.inf,)),
    ],
)
def test_the_last_kept_stage_has_no_threshold(stages_to_include, expected):
    configs = [(_ConstantStage(t), 1) for t in (0.5, 0.7, None)]
    curriculum = standard_curriculum.build_curriculum(
        configs,
        alphabet=make_shipped_env("RGBZoneEnv")[0].alphabet,
        stages_to_include=stages_to_include,
    )
    assert tuple(float(s.threshold) for s in curriculum.stages) == expected


def test_reach_avoid_only_keeps_the_shared_stages_unchanged():
    """Stages 1-4 must not shift, or ``stages_to_include`` means two things."""
    full, reach_avoid = _ladder(reach_avoid_only=False), _ladder(reach_avoid_only=True)
    for (a, n_a), (b, n_b) in zip(full[:4], reach_avoid[:4], strict=True):
        assert a.threshold == b.threshold
        assert n_a == n_b


def test_reach_avoid_only_draws_no_reach_stay_goal():
    assert any(_has_reach_stay(s) for s, _ in _ladder(reach_avoid_only=False))
    assert not any(_has_reach_stay(s) for s, _ in _ladder(reach_avoid_only=True))


def test_avoid_prob_never_reaches_one():
    """Every stage keeps a no-avoid share, so a bare ``F a`` stays in distribution."""
    spec = CurriculumSpec()
    probs = (
        spec.avoid_prob_narrow,
        spec.avoid_prob_wide,
        *spec.stay_avoid_prob,
    )
    assert all(0.0 < p < 1.0 for p in probs)


def test_disjunctive_reaches_are_min_dnf_so_the_weight_walk_sees_real_literals():
    """A sanity check on ``_literals`` for the disjunction shapes the graph slots use."""
    weights = {"x": 1.0, "y": 1.0}
    disj = MultiOrNode([MultiAndNode([_A, NotNode(_C)]), _B])
    assert formula_type_weight(disj, weights, weights) == pytest.approx(1.0)
