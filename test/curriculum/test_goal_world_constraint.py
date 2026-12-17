"""A world is built for the task it will be used for -- in training and in evaluation alike.

`... -> ResetOptions -> Environment.draw_world_type` is the third of the four world-type callers
(after sequence extraction and the sampler's chain filter). What it adds is the direction of the
dependency: FORMULA -> CONSTRAINT -> TYPE. The task is already fixed when the world is drawn, so
the constraint is read off it and the type drawn inside it -- never a type drawn first with
clashing formulas rejected, which accepts at `2 ** -k` for a k-location chain.

It has two halves, because a world is built in two places. Training draws one per curriculum
entry, from the goal that entry ships with (`Goal.world_subcube`). Evaluation draws a whole bank
per *fixed* formula, from the regions that formula's sequences admit (`formula_world_subcubes`) --
where the extra demand is that a formula whose branches need mutually exclusive worlds gets a
region for each, or the bank measures half the formula and reports it as the formula.

Three things are pinned that the primitive tests in `test_world_types.py` cannot see:

* the constraint actually reaches the reset, in both halves, and is non-trivial when the task
  is;
* `draw_world_type` never leaves the cube it is handed, so "safe to draw from" means what
  `world_subcube` promises;
* the regions an evaluation bank is offered are sound, and cover the formula's branches.

That a drawn type is then *realised* needs no assertion here: `FalloutWorld._sample_reset` raises unless
`radiation.sample_field` reports the built field matches the requested type, so these samples
completing is that check.
"""

import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from platoltl.alg.common.reach_avoid.utils.preprocessing import (
    _ldba_and_sequences,
    formula_world_subcubes,
)
from platoltl.alg.common.reach_avoid.world_types import admits
from platoltl.alg.common.samplers.fallout_world import curriculum as fallout_curriculum
from platoltl.alg.common.samplers.fallout_world import (
    eval_sampler as fallout_eval_sampler,
)
from platoltl.alg.common.samplers.pred_inst_curriculum import (
    PredInstMultiRandomStage,
    PredInstRandomCurriculumStage,
)
from platoltl.alg.common.samplers.pred_inst_sampler import ArtificialPredInstSampler
from platoltl.alg.common.samplers.reset_sampler import DefaultResetSampler
from platoltl.alg.common.samplers.utils import standard_curriculum
from platoltl.environments.environment import Environment, ResetOptions
from platoltl.environments.fallout_world.fallout_world import EnvParams, EnvState
from test.conftest import declare_new_env_class_traced, make_shipped_env

# Enough worlds per entry to see the type vary within a cube, few enough to stay a unit test.
NUM_WORLDS = 2


@pytest.fixture(scope="module")
def fallout():
    # FalloutWorld is the only environment with world bits, so it is the only one these tests can
    # be written against -- and the rest of `test/curriculum/` has already spent the process-wide
    # `assert_max_traces` budget on other environments.
    declare_new_env_class_traced(Environment.reset)
    declare_new_env_class_traced(Environment.sample_reset)
    return make_shipped_env("FalloutWorld")


def _stage(env, env_params, index):
    """One shipped fallout stage, resetting into `NUM_WORLDS` worlds instead of a hundred."""
    stages = standard_curriculum.stage_configs(
        pred_inst_sampler=ArtificialPredInstSampler[EnvState](
            alphabet=env.alphabet, state_type=EnvState
        ),
        reset_sampler=DefaultResetSampler[EnvState, EnvParams, ResetOptions](
            num_samples=NUM_WORLDS, env=env, env_params=env_params
        ),
        alg="struct_ltl",
        alphabet=env.alphabet,
        spec=fallout_curriculum._SPEC,
    )
    stage, _ = stages[index]
    return stage


def test_the_goals_constraint_reaches_the_reset(fallout):
    """Stage 4 -- the mixed-conjunction stage -- pins bits, and the worlds get built.

    `care.any()` is the assertion with teeth: an unconstrained cube would sample perfectly
    happily and silently reintroduce the free draw this step replaces.
    """
    env, env_params = fallout
    stage = _stage(env, env_params, 4)
    constrained = 0
    for i in range(12):
        goal, env_states = stage.sample(jax.random.key(i))
        assert env_states.radiation.shape[0] == NUM_WORLDS
        care, _ = (np.asarray(x) for x in goal.world_subcube(env.alphabet))
        constrained += bool(care.any())
    assert constrained, (
        "no sampled goal constrained the world; the subcube is not flowing"
    )


def test_a_reach_only_stage_still_leaves_bits_free(fallout):
    """The complement: constraining is caused by the goal, not by the plumbing existing.

    Stage 0 is single unnegated literals, so a `loc` goal says nothing about radiation and a
    `rad` goal says nothing about any one location -- every bit free. A cube that came out
    pinned here would mean the decode is inventing demands the formula never made.
    """
    env, env_params = fallout
    stage = _stage(env, env_params, 0)
    for i in range(12):
        goal, _ = stage.sample(jax.random.key(i))
        care, _ = (np.asarray(x) for x in goal.world_subcube(env.alphabet))
        assert not care.any()


def test_draw_world_type_stays_inside_the_cube(fallout):
    """Pinned bits take their value, free bits vary -- and both actually happen."""
    env, _ = fallout
    bits = env.alphabet.num_world_bits
    care = np.zeros(bits, dtype=bool)
    val = np.zeros(bits, dtype=bool)
    care[1] = care[4] = True
    val[4] = True
    drawn = np.stack(
        [
            np.asarray(env.draw_world_type(jax.random.key(i), care, val))
            for i in range(64)
        ]
    )
    assert np.array_equal(drawn[:, [1, 4]], np.tile([False, True], (64, 1)))
    assert drawn[:, 0].any() and not drawn[:, 0].all(), "free bits should vary"


@pytest.mark.parametrize(
    ("stage_index", "stage_type"),
    [(0, PredInstRandomCurriculumStage), (4, PredInstMultiRandomStage)],
)
def test_both_stage_kinds_are_sampled_through_the_same_path(
    fallout, stage_index, stage_type
):
    """`PredInstMultiRandomStage` delegates rather than reimplementing the reset call.

    The shipped fallout ladder is plain stages up to 3 and multi stages from 4, so a
    constraint that reached only one kind would be missing from most real draws.
    """
    env, env_params = fallout
    stage = _stage(env, env_params, stage_index)
    assert isinstance(stage, stage_type)
    goal, _ = stage.sample(jax.random.key(0))
    care, _ = goal.world_subcube(env.alphabet)
    assert care.shape == (env.alphabet.num_world_bits,)


# A formula that pins a bit, and one whose two branches need `_loc_1_` cold and hot -- the shape
# that makes a single region per formula a measurement error rather than a rounding one.
EVAL_FORMULAS = [
    "F (_loc_0_ & !_rad_0_)",
    "!(_rad_0_ | _loc_0_) U (_loc_1_ & F _loc_2_)",
]


def _initial_sequences(env, formula):
    jldba, state_to_seqs = _ldba_and_sequences(formula, env)
    return state_to_seqs[int(jldba.initial_state)]


def test_every_region_an_eval_bank_may_draw_from_is_realisable(fallout):
    """Soundness, checked exhaustively over all 2**8 fallout types.

    An eval bank draws freely inside whichever region it picks, so a region holding one type that
    admits no sequence is a run of unwinnable episodes with nothing to flag them: they score zero
    and read as a weak policy.
    """
    env, _ = fallout
    alphabet = env.alphabet
    all_types = np.array(
        list(itertools.product([False, True], repeat=alphabet.num_world_bits)),
        dtype=bool,
    )
    care, val = formula_world_subcubes(EVAL_FORMULAS, env)
    for formula, f_care, f_val in zip(EVAL_FORMULAS, care, val, strict=True):
        seqs = _initial_sequences(env, formula)
        for c, v in zip(f_care, f_val, strict=True):
            inside = [t for t in all_types if not (c & (t ^ v)).any()]
            assert inside, formula
            for t in inside:
                assert any(admits(alphabet, seq, t) for seq in seqs), (formula, t)


def test_a_formula_with_exclusive_branches_gets_a_region_for_each(fallout):
    """Both branches are offered, so the bank does not evaluate one of them and report the formula."""
    env, _ = fallout
    bit = env.alphabet.world_bit_index("_loc_1_", "_rad_0_")
    care, val = formula_world_subcubes([EVAL_FORMULAS[1]], env)
    pinned = {bool(v[bit]) for c, v in zip(care[0], val[0], strict=True) if c[bit]}
    assert pinned == {False, True}


def test_an_eval_bank_is_built_inside_its_formulas_region(fallout):
    """The eval half of the plumbing: the region reaches `make` and the worlds get built.

    `care.any()` is the assertion with teeth: an unconstrained region builds a bank perfectly
    happily, so only the pinned bit distinguishes a constrained draw from a formula-blind one.
    """
    env, env_params = fallout
    care, val = formula_world_subcubes([EVAL_FORMULAS[0]], env)
    assert care[0].any(), (
        "this formula pins a bit; an unpinned region means it is not flowing"
    )
    sampler = fallout_eval_sampler.make(
        jax.random.key(0),
        env,
        env_params,
        jnp.asarray(care[0]),
        jnp.asarray(val[0]),
        None,  # the set pins no instance parameter; only its world region is constrained
        {"thr": None, "coord": None},
        num_episodes=NUM_WORLDS,
    )
    env_states, _ = sampler.sample(jax.random.key(1))
    assert env_states.radiation.shape[0] == 1
