"""The sampler never proposes a chain no world can build.

Satisfiability filtering looks at one step at a time, so it cannot see that
``F (_loc_2_ & !_rad_0_) & F (_rad_0_ & _loc_2_)`` asks location 2 to be cold and then hot.
Before the world-type filter the shipped fallout curriculum emitted exactly that shape in
0.2% of its mixed-conjunction draws -- episodes an agent could not win, and (once the world
is drawn *from* the goal) episodes with no world to draw at all.

Two properties are pinned:

* Nothing infeasible comes out -- of a hand-built worst case, and of the shipped
  curriculum, checked with :func:`solve` rather than with the sampler's own filter, so the
  test fails if the filter is weakened rather than agreeing with itself.
* Feasibility truncates where dedup relaxes. The two filters in pass 1 want opposite
  fallbacks: a repeated goal is dull, an unrealisable one is broken. Getting this backwards
  is silent -- the chain still has the right length -- so it is pinned directly.
"""

import jax
import pytest

from platoltl.alg.common.reach_avoid.world_types import formula_subcubes, solve_steps
from platoltl.alg.common.samplers.boolean_reach_avoid_base import (
    VocabGroup,
    _BooleanReachAvoidSamplerBase,
    _filter_groups,
)
from platoltl.alg.common.samplers.fallout_world import curriculum as fallout_curriculum
from platoltl.alg.common.samplers.pred_inst_curriculum import PredInstMultiRandomStage
from platoltl.alg.common.samplers.utils import standard_curriculum
from platoltl.ltl.logic.boolean_parser import FalseNode, MultiAndNode, NotNode, VarNode
from test.conftest import make_shipped_env

_COLD_2 = MultiAndNode([VarNode("_loc_2_"), NotNode(VarNode("_rad_0_"))])
_HOT_2 = MultiAndNode([VarNode("_rad_0_"), VarNode("_loc_2_")])
_COLD_3 = MultiAndNode([VarNode("_loc_3_"), NotNode(VarNode("_rad_0_"))])


@pytest.fixture(scope="module")
def fallout():
    env, _ = make_shipped_env("FalloutWorld")
    return env


class _Recording(_BooleanReachAvoidSamplerBase):
    """Stops before the Jax form, so the sampled formula pairs can be inspected."""

    def _build_goal(self, reach_avoid, _repeat_last=0):
        return reach_avoid


def _infeasible(alphabet, reach_avoid) -> bool:
    steps = [formula_subcubes(alphabet, r, a) for r, a in reach_avoid]
    return solve_steps(steps, alphabet.num_world_bits) is None


def _sampler(alphabet, reach, avoid=(), **kwargs):
    return _Recording(
        depth=kwargs.pop("depth", 2),
        reach_formulas=list(reach),
        avoid_formulas=list(avoid),
        avoid_prob=kwargs.pop("avoid_prob", 0.0),
        alphabet=alphabet,
        max_length=4,
        **kwargs,
    )


def test_a_chain_truncates_rather_than_asking_for_two_worlds(fallout):
    """The worst case: the only second step is one the first rules out.

    Cold-then-hot at the same location is satisfiable step by step, and dedup keeps it
    (the two sat sets are disjoint, so neither is a subset of the other). Only the chain
    check rejects it -- and the honest response is a depth-1 task, not a depth-2 trap.
    """
    sampler = _sampler(fallout.alphabet, [_COLD_2, _HOT_2], depth=2)
    lengths = set()
    for i in range(64):
        reach_avoid = sampler.sample(jax.random.key(i))
        assert not _infeasible(fallout.alphabet, reach_avoid)
        lengths.add(len(reach_avoid))
    assert lengths == {1}, "every draw should truncate: no pair of these is realisable"


def test_a_feasible_second_step_is_still_reached(fallout):
    """The complement: truncation is caused by infeasibility, not by the filter existing.

    Adding a *different* location's cold conjunction gives every first step a legal
    successor, so the same sampler now runs to full depth.
    """
    sampler = _sampler(fallout.alphabet, [_COLD_2, _HOT_2, _COLD_3], depth=2)
    lengths = {len(sampler.sample(jax.random.key(i))) for i in range(64)}
    assert lengths == {2}


def test_an_avoid_that_would_strand_the_tail_is_not_drawn(fallout):
    """Pass 2 keeps the *rest* of the chain winnable, not just the current step.

    ``_rad_0_`` as the avoid at a cold step is locally fine -- the step is reachable
    without it -- but it pins location 2 cold, which the hot step later in the chain then
    cannot have. The avoid has to see the tail, and dropping the avoid is the fallback
    that always preserves the chain.
    """
    reach = [_COLD_2, _HOT_2, _COLD_3]
    sampler = _sampler(
        fallout.alphabet, reach, avoid=[VarNode("_rad_0_")], depth=3, avoid_prob=1.0
    )
    saw_avoid = False
    for i in range(128):
        reach_avoid = sampler.sample(jax.random.key(i))
        assert not _infeasible(fallout.alphabet, reach_avoid)
        saw_avoid |= any(not isinstance(a, FalseNode) for _, a in reach_avoid)
    assert saw_avoid, "avoid_prob=1 should still place avoids where they are harmless"


def test_zero_bit_envs_never_truncate():
    """Inert where nothing is pinned: with no world bits no chain is ever rejected.

    Same shape of assertion as the fallout case above, so an over-eager filter shows up as a
    shortened chain in an environment that has no feasibility question at all.
    """
    env, _ = make_shipped_env("RGBZoneEnv")
    assert env.alphabet.num_world_bits == 0
    props = [VarNode(p) for p in env.alphabet.propositions]
    sampler = _sampler(env.alphabet, props, avoid=props, depth=4, avoid_prob=1.0)
    lengths = {len(sampler.sample(jax.random.key(i))) for i in range(64)}
    assert lengths == {4}


def test_shipped_fallout_curriculum_emits_nothing_infeasible(fallout):
    """The shipped curriculum emits no infeasible chain, on the real vocabulary.

    Stage 4 is the one sampled: the mixed-conjunction stages are where a world bit can make a
    chain infeasible, and the earlier stages cannot.
    """
    stages = standard_curriculum.stage_configs(
        pred_inst_sampler=None,
        reset_sampler=None,
        alg="struct_ltl",
        alphabet=fallout.alphabet,
        spec=fallout_curriculum._SPEC,
    )
    stage, _ = stages[4]
    subs = stage.stages if isinstance(stage, PredInstMultiRandomStage) else [stage]
    samplers = [
        s.goal_sampler
        for s in subs
        if isinstance(s.goal_sampler, _BooleanReachAvoidSamplerBase)
    ]
    assert samplers

    recorded = []
    original = type(samplers[0])._build_goal
    for sampler in samplers:
        for i in range(150):
            # Capture the formula pairs without depending on the Jax goal shape.
            type(sampler)._build_goal = lambda _s, ra, _repeat_last=0: recorded.append(
                ra
            )
            try:
                sampler.sample(jax.random.key(i))
            finally:
                type(sampler)._build_goal = original
    assert recorded
    bad = [ra for ra in recorded if _infeasible(fallout.alphabet, ra)]
    assert not bad, (
        f"{len(bad)}/{len(recorded)} sampled chains are physically infeasible"
    )


def test_filter_groups_reports_total_filter_out_rather_than_relaxing():
    """A vocabulary filtered down to nothing returns ``None``, not the unfiltered vocabulary.

    Falling back to the unfiltered one is right for a preference and wrong for a constraint;
    ``None`` is what lets the two call sites differ.
    """
    vocab = (((_COLD_2, _HOT_2),), (1.0,), ((),))
    assert _filter_groups(vocab, lambda _f: False) is None
    kept, _, _ = _filter_groups(vocab, lambda f: f is _HOT_2)
    assert kept == ((_HOT_2,),)


def test_per_formula_weights_survive_the_feasibility_filter(fallout):
    """Weights are a parallel array, and the new filter is a second chance to misalign it.

    ``_HOT_2`` is the one dropped after a cold first step, so its weight must go with it --
    otherwise the surviving formula silently inherits the wrong weight.
    """
    vocab = (
        (VocabGroup((_COLD_2, _HOT_2, _COLD_3), formula_weights=(1.0, 2.0, 3.0)),),
    )
    sampler = _sampler(fallout.alphabet, vocab[0], depth=1)
    filtered = _filter_groups(sampler.reach_vocab, lambda f: f is not _HOT_2)
    groups, _, formula_weights = filtered
    assert groups == ((_COLD_2, _COLD_3),)
    assert formula_weights == ((1.0, 3.0),)
