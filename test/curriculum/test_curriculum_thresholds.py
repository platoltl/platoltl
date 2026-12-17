"""`build_curriculum(thresholds=...)` overrides promotion thresholds of every stage but the last."""

import jax.numpy as jnp
import numpy as np
import pytest
from omegaconf import OmegaConf

from platoltl.alg.common.samplers.pred_inst_curriculum import PredInstCurriculumStage
from platoltl.alg.common.samplers.utils import standard_curriculum
from platoltl.environments.predicates import Alphabet, Domain, PredicateSpec

_XY = Domain("xy", dim=2, low=-1.0, high=1.0, tol=0.2, margin=0.0, keepout=0.5)
_ALPHABET = Alphabet([PredicateSpec("pos", (_XY,), cap=1)], {"pos": 2})


class _Stage(PredInstCurriculumStage):
    def sample(self, key):
        return jnp.zeros(()), jnp.zeros(())


def _thresholds(own, thresholds=None, stages_to_include=None):
    curriculum = standard_curriculum.build_curriculum(
        [(_Stage(t), 2) for t in own],
        alphabet=_ALPHABET,
        thresholds=thresholds,
        stages_to_include=stages_to_include,
    )
    return [
        float(curriculum.threshold(jnp.asarray(i)))
        for i in range(len(curriculum.stages))
    ]


def test_none_keeps_each_stages_own():
    assert _thresholds([0.5, 0.6, None]) == pytest.approx([0.5, 0.6, np.inf])


def test_a_float_applies_to_every_stage_but_the_last():
    assert _thresholds([0.5, 0.6, 0.7], 0.9) == pytest.approx([0.9, 0.9, np.inf])


@pytest.mark.parametrize(
    "given", [[0.8, 0.85], [0.8, 0.85, 0.1], [0.8, 0.85, 0.1, 0.2]]
)
def test_a_sequence_gives_one_per_stage_and_the_rest_is_ignored(given):
    assert _thresholds([0.5, 0.6, None], given) == pytest.approx([0.8, 0.85, np.inf])


def test_a_list_from_the_config_is_accepted():
    given = OmegaConf.create({"t": [0.8, 0.85]}).t
    assert _thresholds([0.5, 0.6, None], given) == pytest.approx([0.8, 0.85, np.inf])


def test_a_short_sequence_is_rejected():
    with pytest.raises(ValueError, match="1 entries for a 3-stage curriculum"):
        _thresholds([0.5, 0.6, None], [0.8])


def test_entries_follow_stage_configs_positions_when_stages_are_filtered():
    """Stage numbering follows `stage_configs`, so a filtered ladder keeps each stage's entry."""
    assert _thresholds(
        [0.5, 0.6, 0.65, None], [0.8, 0.85, 0.88], stages_to_include=[2, 4]
    ) == pytest.approx([0.85, np.inf])
