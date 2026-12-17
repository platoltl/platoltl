"""`solve` proposes, `admits` disposes -- the world-type feasibility primitives.

The tests that matter here are the two that keep the design honest:

* `test_solve_is_exact` -- `solve` returns a cube iff *some* type is admitted, checked against
  an exhaustive scan over all 2**8 fallout types. This is what licences using a
  witness-per-step search as a decision procedure rather than an under-approximation.
* `test_admits_mask_agrees_with_admits` -- the on-device mask computes the same predicate as
  the numpy one. They are two shapes of one fact, which is only safe while this passes.
"""

import itertools

import jax.numpy as jnp
import numpy as np
import pytest

from platoltl.alg.common.reach_avoid.jax_reach_avoid_sequence import JaxReachAvoidSequence
from platoltl.alg.common.reach_avoid.utils import path_search
from platoltl.alg.common.reach_avoid.utils.preprocessing import (
    _build_ldba,
    preprocess_formulas,
)
from platoltl.alg.common.reach_avoid.world_types import (
    InfeasibleFormulaError,
    admits,
    admits_mask,
    drop_infeasible,
    encoded_sequence_subcubes,
    sequence_subcubes,
    solve,
    step_subcubes,
)
from platoltl.alg.common.samplers.goal import Goal, ReachAvoidGoal
from test.conftest import make_shipped_env

# Chosen to exercise the interesting structure rather than to cover the shipped sets:
# a plain reach, a conjunction that pins a bit, a step admitted by a genuine union of two
# unmergeable cubes, an until whose discharge instant is unconstrained, a formula whose
# sequences need mutually exclusive types, and one that is logically satisfiable but
# physically infeasible.
FORMULAS = [
    "F _loc_0_",
    "F (_loc_0_ & !_rad_0_)",
    "F ((_loc_0_ & !_rad_0_) | (_loc_1_ & _rad_0_))",
    "!_rad_0_ U _loc_0_",
    "!(_rad_0_ | _loc_0_) U (_loc_1_ & F _loc_2_)",
    "G (_rad_0_ => F _loc_0_) & F (_loc_1_ & F _loc_2_)",
    "F (_rad_0_ & _loc_0_) & F (!_rad_0_ & _loc_0_)",
]

INFEASIBLE = "F (_rad_0_ & _loc_0_) & F (!_rad_0_ & _loc_0_)"

# One (loc_i, rad_0) bit per location, so this tracks the shipped `loc:` count (6 since W4).
NUM_FALLOUT_BITS = 6


@pytest.fixture(scope="module")
def fallout():
    env, _ = make_shipped_env("FalloutWorld")
    return env


@pytest.fixture(scope="module")
def all_types(fallout):
    """Every world type, as ``(2 ** num_world_bits, num_world_bits)`` bools."""
    bits = fallout.alphabet.num_world_bits
    return np.array(list(itertools.product([False, True], repeat=bits)), dtype=bool)


def sequences_for(env, formula):
    ldba = _build_ldba(formula, env)
    return path_search.compute_sequences(ldba, num_loops=2)


def initial_sequences(env, formula):
    ldba = _build_ldba(formula, env)
    seqs = path_search.compute_sequences(ldba, num_loops=2)
    return seqs[ldba.initial_state]


def test_fallout_has_one_bit_per_location(fallout):
    assert fallout.alphabet.num_world_bits == NUM_FALLOUT_BITS
    assert fallout.alphabet.world_bits[3] == ("_loc_3_", "_rad_0_")


def test_a_step_is_a_union_of_subcubes_not_a_subcube(fallout):
    """The fact the whole design turns on, in its smallest real form.

    A step reachable by two unrelated letters -- `loc_0` cold, or `loc_1` hot -- is admitted
    by the union of two cubes that pin *different* bits to *different* values. No single
    `(care, val)` is that union: caring about both bits would demand both at once, caring
    about neither would admit a world that is hot at `loc_0` and cold at `loc_1`. That is why
    a step is carried as a set of cubes, and why `solve` has to choose among them rather than
    intersect them.
    """
    alphabet = fallout.alphabet
    cold = alphabet.world_bit_index("_loc_0_", "_rad_0_")
    hot = alphabet.world_bit_index("_loc_1_", "_rad_0_")

    (seq,) = initial_sequences(
        fallout, "F ((_loc_0_ & !_rad_0_) | (_loc_1_ & _rad_0_))"
    )[:1]
    care, val = step_subcubes(alphabet, *seq.reach_avoid[0])
    expected = {(cold, False), (hot, True)}
    assert len(care) == len(expected)
    assert {
        (int(np.flatnonzero(c)[0]), bool(v[np.flatnonzero(c)[0]]))
        for c, v in zip(care, val, strict=True)
    } == expected


def test_a_step_whose_letters_tile_a_bit_leaves_it_free(fallout):
    """The complementary fact: cubes are widened, so silence really does stay silent.

    `F loc_0` is silent about radiation, and silence is not negation: it compiles to *both*
    letters, each of which pins the `(loc_0, rad_0)` bit -- an assignment naming `loc_0`
    always says whether `rad_0` holds there. The two halves tile the bit, so they are merged
    into the one cube that cares about nothing. This is not cosmetic. `solve` commits to a
    single cube per step, so without the merge half the worlds would be refused for a formula
    every world realises, and a location's radiation would end up correlated with whether the
    goal happened to name it. `F rad_0` is the containment shape of the same thing: `rad_0`
    alone is realisable everywhere, so the cubes that additionally name a location are
    dropped. Naming `!rad_0` in the formula is what genuinely pins the bit.
    """
    alphabet = fallout.alphabet
    bit = alphabet.world_bit_index("_loc_0_", "_rad_0_")

    for formula in ("F _loc_0_", "F _rad_0_"):
        (free,) = initial_sequences(fallout, formula)[:1]
        care, _ = step_subcubes(alphabet, *free.reach_avoid[0])
        assert not care.any(), formula

    (pinned,) = initial_sequences(fallout, "F (_loc_0_ & !_rad_0_)")[:1]
    care, val = step_subcubes(alphabet, *pinned.reach_avoid[0])
    assert care[:, bit].all()
    assert not val[:, bit].any()


def test_until_does_not_constrain_the_instant_it_is_discharged(fallout):
    """`!rad U loc_0` admits arriving at a hot `loc_0` -- the discharge instant is free."""
    alphabet = fallout.alphabet
    bit = alphabet.world_bit_index("_loc_0_", "_rad_0_")
    hot = np.zeros(alphabet.num_world_bits, dtype=bool)
    hot[bit] = True
    seqs = initial_sequences(fallout, "!_rad_0_ U _loc_0_")
    assert any(admits(alphabet, seq, hot) for seq in seqs)


def test_one_formula_can_need_mutually_exclusive_types(fallout):
    """Two sequences of one formula requiring `loc_1` cold and hot.

    This is the fact that rules out summarising a formula as a single subcube, and the reason
    the world type is drawn per reset rather than pinned per formula.
    """
    alphabet = fallout.alphabet
    bit = alphabet.world_bit_index("_loc_1_", "_rad_0_")
    cubes = [
        solve(alphabet, seq)
        for seq in initial_sequences(
            fallout, "!(_rad_0_ | _loc_0_) U (_loc_1_ & F _loc_2_)"
        )
    ]
    pinned = {bool(val[bit]) for care, val in cubes if care is not None and care[bit]}
    assert pinned == {False, True}


def test_solve_is_exact(fallout, all_types):
    """`solve(seq) is not None` iff some type admits `seq`, and its cube is sound."""
    alphabet = fallout.alphabet
    for formula in FORMULAS:
        for seqs in sequences_for(fallout, formula).values():
            for seq in seqs:
                admitted = [t for t in all_types if admits(alphabet, seq, t)]
                cube = solve(alphabet, seq)
                assert (cube is not None) == bool(admitted), (formula, seq)
                if cube is None:
                    continue
                care, val = cube
                # Every type in the returned cube must really be admitted.
                inside = [t for t in all_types if not (care & (t ^ val)).any()]
                assert inside, (formula, seq)
                assert all(admits(alphabet, seq, t) for t in inside), (formula, seq)


def test_solve_randomisation_spreads_across_branches(fallout):
    """The rng argument must reach different witnesses, not just reorder one answer.

    Needs a step whose cubes survive widening -- two unrelated letters, as in
    `test_a_step_is_a_union_of_subcubes_not_a_subcube`. Anything mergeable has one answer,
    and a deterministic `solve` would pass such a test vacuously.
    """
    alphabet = fallout.alphabet
    (seq,) = initial_sequences(
        fallout, "F ((_loc_0_ & !_rad_0_) | (_loc_1_ & _rad_0_))"
    )[:1]
    rng = np.random.default_rng(0)
    cubes = {
        tuple(np.concatenate(solve(alphabet, seq, rng)).tolist()) for _ in range(64)
    }
    assert len(cubes) > 1


def test_a_logically_satisfiable_formula_can_be_physically_infeasible(fallout):
    """The new class of check: the LDBA is non-empty but no world realises any sequence."""
    alphabet = fallout.alphabet
    seqs = initial_sequences(fallout, INFEASIBLE)
    assert seqs, "the LDBA is non-empty -- the formula is logically satisfiable"
    assert all(solve(alphabet, seq) is None for seq in seqs)


def test_infeasible_formula_is_rejected_at_preprocessing(fallout):
    """An infeasible formula raises at extraction, naming the formula."""
    with pytest.raises(InfeasibleFormulaError, match="physically infeasible"):
        preprocess_formulas([INFEASIBLE], fallout)


def test_feasible_formulas_survive_preprocessing(fallout):
    """...and the drop is not indiscriminate: everything else still preprocesses."""
    feasible = [f for f in FORMULAS if f != INFEASIBLE]
    _, seqs = preprocess_formulas(feasible, fallout)
    assert seqs.reach.shape[0] == len(feasible)


def test_drop_keeps_only_sequences_some_world_realises(fallout):
    alphabet = fallout.alphabet
    formula = "!(_rad_0_ | _loc_0_) U (_loc_1_ & F _loc_2_)"
    state_to_seqs = sequences_for(fallout, formula)
    ldba = _build_ldba(formula, fallout)
    kept = drop_infeasible(alphabet, state_to_seqs, ldba.initial_state, formula)
    for state, seqs in kept.items():
        assert all(solve(alphabet, seq) is not None for seq in seqs)
        assert all(seq in state_to_seqs[state] for seq in seqs)


def test_admits_mask_agrees_with_admits(fallout, all_types):
    """The device mask and the numpy predicate are the same function."""
    alphabet = fallout.alphabet
    care, val = (jnp.asarray(x) for x in alphabet.assignment_constraints)
    for formula in FORMULAS:
        state_to_seqs = sequences_for(fallout, formula)
        batched = JaxReachAvoidSequence.from_state_to_seqs(state_to_seqs, fallout)
        for state, seqs in state_to_seqs.items():
            for t in all_types:
                mask = admits_mask(
                    care,
                    val,
                    batched.reach[state],
                    batched.avoid[state],
                    jnp.asarray(t),
                )
                for i, seq in enumerate(seqs):
                    assert bool(mask[i]) == admits(alphabet, seq, t), (
                        formula,
                        state,
                        i,
                    )


def test_encoded_subcubes_agree_with_the_python_form(fallout):
    """The padded index arrays and the Python sequence say the same thing about the world.

    The second place one encoding is read (`admits_mask` is the first), and the goal that
    reaches the reset carries only the encoded form -- so a drift here would constrain the
    drawn world by a sequence subtly unlike the one the agent is then given.
    """
    alphabet = fallout.alphabet
    for formula in FORMULAS:
        state_to_seqs = sequences_for(fallout, formula)
        batched = JaxReachAvoidSequence.from_state_to_seqs(state_to_seqs, fallout)
        for state, seqs in state_to_seqs.items():
            for i, seq in enumerate(seqs):
                got = encoded_sequence_subcubes(
                    alphabet, batched.reach[state][i], batched.avoid[state][i]
                )
                expected = sequence_subcubes(alphabet, seq)
                assert len(got) == len(expected), (formula, state, i)
                for (c_g, v_g), (c_e, v_e) in zip(got, expected, strict=True):
                    assert np.array_equal(c_g, c_e), (formula, state, i)
                    assert np.array_equal(v_g, v_e), (formula, state, i)


def test_a_goals_subcube_names_only_worlds_that_realise_it(fallout, all_types):
    """`Goal.world_subcube` is safe to draw from: every type in it admits the sequence.

    This is the contract the reset relies on -- it draws freely inside the cube, so a cube
    containing one bad type is an unwinnable episode with nothing to flag it.
    """
    alphabet = fallout.alphabet
    checked = 0
    for formula in FORMULAS:
        if formula == INFEASIBLE:
            continue
        state_to_seqs = sequences_for(fallout, formula)
        batched = JaxReachAvoidSequence.from_state_to_seqs(state_to_seqs, fallout)
        for state, seqs in state_to_seqs.items():
            for i, seq in enumerate(seqs):
                goal = ReachAvoidGoal(
                    pred_inst_params=None,
                    seq=JaxReachAvoidSequence(
                        reach=batched.reach[state][i], avoid=batched.avoid[state][i]
                    ),
                )
                care, val = (np.asarray(x) for x in goal.world_subcube(alphabet))
                inside = [t for t in all_types if not (care & (t ^ val)).any()]
                assert inside, (formula, state, i)
                for t in inside:
                    assert admits(alphabet, seq, t), (formula, state, i, t)
                checked += 1
    assert checked


def test_a_goal_without_a_sequence_constrains_nothing(fallout):
    """The base answer is the whole space -- exact where there are no bits, and the reason
    `fallout_world/curriculum.py` refuses LTL2Action rather than letting it draw freely."""
    care, val = Goal(pred_inst_params=None).world_subcube(fallout.alphabet)
    assert care.shape == (NUM_FALLOUT_BITS,)
    assert not np.asarray(care).any() and not np.asarray(val).any()


@pytest.mark.parametrize("name", ["PosesEnv", "RGBZoneEnv"])
def test_zero_bit_envs_are_inert_by_algebra(name):
    """No dependencies means an empty cube, a vacuous `admits`, and nothing ever dropped."""
    env, _ = make_shipped_env(name)
    alphabet = env.alphabet
    assert alphabet.num_world_bits == 0
    empty = np.zeros(0, dtype=bool)
    prop = alphabet.propositions[0]
    for seq in initial_sequences(env, f"F {prop}"):
        assert admits(alphabet, seq, empty)
        care, val = solve(alphabet, seq)
        assert care.shape == (0,) and val.shape == (0,)
    batched = JaxReachAvoidSequence.from_state_to_seqs(
        sequences_for(env, f"F {prop}"), env
    )
    goal = ReachAvoidGoal(
        pred_inst_params=None,
        seq=JaxReachAvoidSequence(reach=batched.reach[0][0], avoid=batched.avoid[0][0]),
    )
    care, val = goal.world_subcube(alphabet)
    assert care.shape == (0,) and val.shape == (0,)
