"""What the standard curriculum actually samples, per stage and per slot.

Declared weights are three composed layers away from the realised distribution: group
weights pick a formula *shape*, per-formula predicate-type weights pick within the shape,
and ``_filter_groups`` then discards whatever is unsatisfiable given the step already
drawn. So the only honest statement of "``_rad_0_`` is a hazard, not a goal" is measured off
sampled goals, which is what this module does.

Counted by what a literal demands, not by which slot it sits in. A reach
``_loc_0_ & !_rad_0_`` mentions ``rad`` in the reach slot and means the exact opposite of
"``rad`` is a goal" -- it asks for the location *while it is cold*. Counting slots alone
therefore reads a de-privileged ``rad`` as a privileged one, and the harder the weights push
``rad`` out of goals the more such clauses they produce, so the measure moves against the
design it is checking. The split that means what it says is make-true (positive in a
reach, negated in an avoid) against make-false (negated in a reach, positive in an
avoid) -- which is also exactly how ``type_weight_fn`` assigns the two weight tables to a
literal, so the measurement and the mechanism speak one language.

The measurement doubles as documentation: ``print_marginals()`` renders the same table for
any environment, and is what to run after changing a weight.
"""

from collections import Counter
from typing import NamedTuple
from unittest.mock import patch

import jax
import pytest

from platoltl.alg.common.reach_avoid.reach_avoid_sequence import EPSILON
from platoltl.alg.common.samplers.boolean_graph_samplers import (
    GraphBooleanReachAvoidSampler,
    GraphBooleanReachStaySampler,
)
from platoltl.alg.common.samplers.pred_inst_curriculum import (
    PredInstMultiRandomStage,
    PredInstRandomCurriculumStage,
)
from platoltl.alg.common.samplers.utils import standard_curriculum
from platoltl.alg.common.samplers.utils.predicate_types import _literals, predicate_type
from platoltl.environments.fallout_world.fallout_world import FalloutWorld
from platoltl.environments.rgb_zone_env.rgb_zone_env import RGBZoneEnv
from test.conftest import make_shipped_env

pytestmark = pytest.mark.slow

_NUM_SAMPLES = 400


class _Dummy:
    """Stands in for the config / pred-inst / reset samplers, which are not exercised."""


def _goal_samplers(stage):
    """Every Boolean goal sampler reachable from a stage (a mixed stage has several)."""
    if isinstance(stage, PredInstMultiRandomStage):
        return [s.goal_sampler for s in stage.stages]
    if isinstance(stage, PredInstRandomCurriculumStage):
        return [stage.goal_sampler]
    return []


def _sample_reach_avoids(sampler, num_samples=_NUM_SAMPLES):
    """The ``(reach, avoid)`` pairs a sampler draws, captured before materialisation.

    ``_build_goal`` is the last hook that still sees plain ``BooleanNode``s — after it the
    formulas are graphs or clause arrays. Patching it on the class (samplers are frozen eqx
    Modules, so there is no instance to patch) records them without duplicating the
    sampling logic.
    """
    captured: list = []

    def _record(_self, reach_avoid, _repeat_last=0):
        captured.append(list(reach_avoid))

    key = jax.random.key(0)
    targets = (GraphBooleanReachAvoidSampler, GraphBooleanReachStaySampler)
    with (
        patch.object(targets[0], "_build_goal", _record),
        patch.object(targets[1], "_build_goal", _record),
    ):
        for _ in range(num_samples):
            key, subkey = jax.random.split(key)
            sampler.sample(subkey)
    return captured


class Marginals(NamedTuple):
    """Literal counts by predicate type, split by slot *and* polarity.

    The four leaves are the raw measurement; the properties are the two readings of it.
    ``reach``/``avoid`` answer "where does this predicate appear", ``make_true``/
    ``make_false`` answer "what is the agent being asked to do about it" -- and only the
    second is what the weight tables set.
    """

    reach_pos: Counter
    reach_neg: Counter
    avoid_pos: Counter
    avoid_neg: Counter

    @property
    def reach(self) -> Counter:
        return self.reach_pos + self.reach_neg

    @property
    def avoid(self) -> Counter:
        return self.avoid_pos + self.avoid_neg

    @property
    def make_true(self) -> Counter:
        """Literals the step asks to hold: a reach's positives, an avoid's negations."""
        return self.reach_pos + self.avoid_neg

    @property
    def make_false(self) -> Counter:
        """Literals the step asks to fail: a reach's negations, an avoid's positives.

        An avoid is a set to stay *out* of, so making one of its positive literals false is
        how the step is met -- which is why a positive literal in an avoid counts here and
        not with the reach's positives.
        """
        return self.reach_neg + self.avoid_pos

    def __add__(self, other: "Marginals") -> "Marginals":
        return Marginals(*(a + b for a, b in zip(self, other, strict=True)))

    @classmethod
    def empty(cls) -> "Marginals":
        return cls(Counter(), Counter(), Counter(), Counter())


def _type_counts(sequences) -> Marginals:
    """Literal counts by predicate type, split into the four (slot, polarity) buckets."""
    out = Marginals.empty()
    for sequence in sequences:
        for reach, avoid in sequence:
            for slot, (pos, neg) in (
                (reach, (out.reach_pos, out.reach_neg)),
                (avoid, (out.avoid_pos, out.avoid_neg)),
            ):
                if slot is None or slot is EPSILON:
                    continue
                for name, polarity in _literals(slot):
                    (pos if polarity else neg)[predicate_type(name)] += 1
    return out


def _stage_marginals(env_cls, spec, num_samples=_NUM_SAMPLES) -> list[Marginals]:
    """Per-stage :class:`Marginals` for one environment's curriculum.

    ``num_samples`` is worth lowering for the wide-vocabulary environments: sampling is
    linear in the vocabulary (``_filter_groups`` walks every formula per step), so XYZRPY's
    ~21k formulas cost roughly 300x what RGBZone's 15 do.
    """
    env, _ = make_shipped_env(env_cls.__name__)
    stages = standard_curriculum.stage_configs(
        pred_inst_sampler=_Dummy(),
        reset_sampler=_Dummy(),
        alg="ltl_gnn",
        alphabet=env.alphabet,
        spec=spec,
    )
    out = []
    for stage, _num_samples in stages:
        totals = Marginals.empty()
        for sampler in _goal_samplers(stage):
            totals += _type_counts(_sample_reach_avoids(sampler, num_samples))
        out.append(totals)
    return out


def _share(counts: Counter, predicate: str) -> float:
    total = sum(counts.values())
    return counts[predicate] / total if total else 0.0


def test_fallout_rad_is_sampled_as_a_hazard_not_a_goal():
    """The reach/avoid type weights show up in the realised marginals, not just the declaration.

    The two weight tables run over one shared vocabulary, so ``rad``'s asymmetry is only
    observable end to end. Group weights and the satisfiability filter both carry it: dropping the
    unsatisfiable ``loc_i & loc_j`` pairs leaves ``conj2`` entirely ``rad_0 & loc_i``, making the
    group 100% rad-bearing in a way no per-formula weight inside it can express, so a group drawn
    on its declared weight alone inverts the asymmetry at stage 4.
    """
    marginals = _stage_marginals(
        FalloutWorld,
        standard_curriculum.CurriculumSpec(
            reach_type_weights={"rad": 0.2, "loc": 1.0},
            avoid_type_weights={"rad": 3.0, "loc": 1.0},
        ),
    )

    # Stages 3+ are the ones with an avoid slot at all, and so the ones where "hazard" has
    # anywhere to show up.
    for stage in marginals[2:]:
        assert _share(stage.make_false, "rad") > _share(stage.make_true, "rad"), (
            f"make-true {stage.make_true} / make-false {stage.make_false}"
        )

    # ``_rad_0_`` stays a legal goal — de-privileged, not banned.
    assert any(stage.make_true["rad"] > 0 for stage in marginals)


def test_every_stage_samples_something_in_every_env():
    """No stage may be a dead branch: an empty slot everywhere means a wasted rung."""
    for env_cls, spec in (
        (RGBZoneEnv, standard_curriculum.CurriculumSpec()),
        (FalloutWorld, standard_curriculum.CurriculumSpec(num_stay=(5, 10))),
    ):
        marginals = _stage_marginals(env_cls, spec)
        assert len(marginals) == standard_curriculum._NUM_STAGES
        for i, stage in enumerate(marginals):
            assert sum(stage.reach.values()) > 0, f"{env_cls.__name__} stage {i + 1}"


def test_avoids_appear_only_from_the_avoid_stages_onward():
    """Stages 1-2 are pure reach; the avoid slot opens at stage 3 and never closes."""
    marginals = _stage_marginals(RGBZoneEnv, standard_curriculum.CurriculumSpec())
    avoid_totals = [sum(stage.avoid.values()) for stage in marginals]

    assert avoid_totals[0] == 0
    assert avoid_totals[1] == 0
    assert all(total > 0 for total in avoid_totals[2:])


def print_marginals(
    env_cls, spec=None, num_samples=_NUM_SAMPLES
):  # pragma: no cover - a reporting helper
    """Render the per-stage predicate-type marginals as a Markdown table.

    Reported as make-true / make-false, the reading the weight tables set — see the module
    docstring for why the reach / avoid slot shares are the misleading pair.
    """
    marginals = _stage_marginals(
        env_cls, spec or standard_curriculum.CurriculumSpec(), num_samples
    )
    types = sorted({t for s in marginals for t in (*s.make_true, *s.make_false)})
    header = " | ".join(
        ["stage", *(f"true {t}" for t in types), *(f"false {t}" for t in types)]
    )
    print(f"\n### {env_cls.__name__}\n\n{header}")
    print(" | ".join(["---"] * (1 + 2 * len(types))))
    for i, stage in enumerate(marginals):
        cells = [f"{_share(stage.make_true, t):.2f}" for t in types]
        cells += [f"{_share(stage.make_false, t):.2f}" for t in types]
        print(" | ".join([str(i + 1), *cells]))
