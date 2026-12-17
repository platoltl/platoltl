"""The standard curriculum's set-down branch and its sampler."""

import dataclasses

import jax
import numpy as np
import pytest

from platoltl.alg.common.samplers.utils import standard_curriculum
from platoltl.alg.common.samplers.utils.predicate_types import predicate_type
from platoltl.alg.common.samplers.utils.standard_curriculum import (
    CurriculumSpec,
    SetDownSpec,
)
from platoltl.alg.struct_ltl.samplers.boolean_samplers import BooleanSetDownSampler
from platoltl.ltl.logic.boolean_parser import MultiAndNode, VarNode
from test.conftest import make_shipped_env

_WEIGHTS = {"pos": 1.0, "rot": 1.0, "has": 1.0}
_SPEC = CurriculumSpec(reach_type_weights=_WEIGHTS, avoid_type_weights=_WEIGHTS)
_SET_DOWN = SetDownSpec(released="has", anchor="pos", share=0.1)


@pytest.fixture(scope="module")
def alphabet():
    env, _ = make_shipped_env("FrankaCubesEnv", num_colors=3)
    return env.alphabet


def _stage_five(alphabet, spec, alg="struct_ltl"):
    stages = standard_curriculum.stage_configs(
        pred_inst_sampler=None,
        reset_sampler=None,
        alg=alg,
        alphabet=alphabet,
        spec=spec,
        reach_avoid_only=True,
    )
    return stages[4][0]


def test_branch_takes_its_share_and_scales_the_rest(alphabet):
    without = _stage_five(alphabet, _SPEC)
    with_ = _stage_five(alphabet, dataclasses.replace(_SPEC, set_down=_SET_DOWN))

    assert not any(
        isinstance(b.goal_sampler, BooleanSetDownSampler) for b in without.stages
    )
    assert isinstance(with_.stages[-1].goal_sampler, BooleanSetDownSampler)
    assert len(with_.stages) == len(without.stages) + 1
    np.testing.assert_allclose(float(with_.probs[-1]), 0.1, rtol=1e-6)
    np.testing.assert_allclose(
        np.asarray(with_.probs[:-1]), 0.9 * np.asarray(without.probs), rtol=1e-6
    )


def test_vocabulary_is_every_has_pos_pair(alphabet):
    stage = _stage_five(alphabet, dataclasses.replace(_SPEC, set_down=_SET_DOWN))
    sampler = stage.stages[-1].goal_sampler
    formulas = [f for group in sampler.reach_vocab[0] for f in group]
    pairs = {frozenset(o.name for o in f.operands) for f in formulas}
    has = [p for p in alphabet.propositions if predicate_type(p) == "has"]
    pos = [p for p in alphabet.propositions if predicate_type(p) == "pos"]
    assert pairs == {frozenset((h, a)) for h in has for a in pos}


def test_sequence_releases_in_place(alphabet):
    """Step 0 reaches ``h ∧ a``; step 1 reaches ``a ∧ ¬h`` and avoids ``¬a``."""
    stage = _stage_five(alphabet, dataclasses.replace(_SPEC, set_down=_SET_DOWN))
    sampler = stage.stages[-1].goal_sampler
    props = alphabet.propositions
    for seed in range(8):
        seq = sampler.sample(jax.random.key(seed)).seq
        idx = np.asarray(seq.reach_clauses)
        neg = np.asarray(seq.reach_negatives)
        step0 = {
            (props[i], bool(n)) for i, n in zip(idx[0], neg[0], strict=False) if i >= 0
        }
        step1 = {
            (props[i], bool(n)) for i, n in zip(idx[1], neg[1], strict=False) if i >= 0
        }
        (held,) = [p for p, _ in step0 if predicate_type(p) == "has"]
        (anchor,) = [p for p, _ in step0 if predicate_type(p) == "pos"]
        assert step0 == {(held, False), (anchor, False)}
        assert step1 == {(held, True), (anchor, False)}
        assert np.all(idx[2] < 0)

        assert list(np.asarray(seq.num_avoid_clauses)[:2]) == [0, 1]
        avoid = np.asarray(seq.avoid_clauses)[1, 0]
        avoid_neg = np.asarray(seq.avoid_negatives)[1, 0]
        assert [
            (props[i], bool(n))
            for i, n in zip(avoid, avoid_neg, strict=False)
            if i >= 0
        ] == [(anchor, True)]


def test_non_strict_sequence_drops_only_the_release_step_avoid(alphabet):
    """``strict=False`` keeps both reach steps and leaves step 1 with no avoid clause."""
    soft = dataclasses.replace(_SET_DOWN, strict=False)
    strict_sampler = (
        _stage_five(alphabet, dataclasses.replace(_SPEC, set_down=_SET_DOWN))
        .stages[-1]
        .goal_sampler
    )
    soft_sampler = (
        _stage_five(alphabet, dataclasses.replace(_SPEC, set_down=soft))
        .stages[-1]
        .goal_sampler
    )
    for seed in range(8):
        key = jax.random.key(seed)
        strict_seq = strict_sampler.sample(key).seq
        soft_seq = soft_sampler.sample(key).seq
        for field in ("reach_clauses", "reach_negatives"):
            np.testing.assert_array_equal(
                np.asarray(getattr(soft_seq, field)),
                np.asarray(getattr(strict_seq, field)),
            )
        assert list(np.asarray(soft_seq.num_avoid_clauses)[:2]) == [0, 0]
        assert np.all(np.asarray(soft_seq.avoid_clauses)[:2] < 0)


def test_sampler_rejects_a_reach_without_exactly_one_released_literal(alphabet):
    pos0, pos1 = VarNode("_pos_0_"), VarNode("_pos_1_")
    has0, has1 = VarNode("_has_0_"), VarNode("_has_1_")
    kwargs = {
        "released": frozenset(("_has_0_", "_has_1_")),
        "alphabet": alphabet,
        "max_length": 3,
        "max_clauses": 4,
    }
    with pytest.raises(ValueError, match="exactly one released"):
        BooleanSetDownSampler(reach_formulas=[MultiAndNode([pos0, pos1])], **kwargs)
    with pytest.raises(ValueError, match="exactly one released"):
        BooleanSetDownSampler(reach_formulas=[MultiAndNode([has0, has1])], **kwargs)
    with pytest.raises(ValueError, match="two propositions"):
        BooleanSetDownSampler(reach_formulas=[pos0], **kwargs)


def test_spec_validation_and_graph_backbones(alphabet):
    with pytest.raises(ValueError, match="share"):
        SetDownSpec(released="has", anchor="pos", share=0.0)
    with pytest.raises(ValueError, match="must differ"):
        SetDownSpec(released="has", anchor="has", share=0.1)
    with pytest.raises(ValueError, match="StructLTL-only"):
        _stage_five(
            alphabet, dataclasses.replace(_SPEC, set_down=_SET_DOWN), alg="ltl_gnn"
        )
