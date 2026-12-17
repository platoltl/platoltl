"""The agent does not commit to a plan the world it is in cannot carry out.

`AutomatonAgent._choose_sequences` is the fourth and last world-type caller, and the only one
that runs per step. The other three shape what *can* be built; this one is the consequence at
runtime: the LDBA offers every sequence that satisfies the formula logically, and which of them
this episode's world realises was settled at its reset.

Why a mask and not a better critic: the critic sees the observation, and the observation does not
say whether the location it is heading for is hot. Asked to value a plan the world forbids, it
answers from the plans it has seen -- confidently, and the confident answer wins the argmax. The
episode is then lost in its first step, to a commitment nothing later can revise, and the failure
is indistinguishable in the score from a policy that simply could not navigate.

The two halves are equally load-bearing and are both asserted here: the mask must remove the
sequences the world forbids, and it must remove *only* those. A mask that fired in a permissive
world would be a silent policy override -- the agent forced onto a plan its critic ranked last,
for no reason the world gave.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from platoltl.alg.common.agent.automaton_agent import AutomatonAgent
from platoltl.alg.common.reach_avoid.utils.preprocessing import _preprocess_formula
from platoltl.environments.environment import Environment, ResetOptions
from test.conftest import declare_new_env_class_traced, make_shipped_env

# Two independent ways to satisfy it: reach `_loc_0_` while it is hot, or `_loc_1_` while it is
# cold. Measured: 4 sequences from the initial state, all four realisable when `_loc_0_` is hot
# and exactly one -- the last -- when `_loc_0_` and `_loc_1_` are both cold.
BRANCHING = "F (_loc_0_ & _rad_0_ & F _loc_2_) | F (_loc_1_ & !_rad_0_ & F _loc_3_)"

# The bits the two worlds below pin. Both branches must be pinned, not just the one under test:
# leaving `_loc_1_` to a free draw would half the time also close the second branch, leaving the
# world realising nothing and the mask with nothing to choose between.
PERMISSIVE = {"_loc_0_": True, "_loc_1_": False}  # both branches open
RESTRICTIVE = {"_loc_0_": False, "_loc_1_": False}  # only the `_loc_1_` branch open

# Which candidate each world should yield: the critic's own favourite where the world forbids
# nothing, and the sole survivor where it forbids three.
CRITICS_PICK = 0
SOLE_SURVIVOR = 3


class _PrefersTheFirst(eqx.Module):
    """A critic that always ranks sequence 0 highest, so an unmasked argmax picks it.

    A stub rather than a trained model because the point is *which candidates reach the argmax*,
    and a stub states that with no appeal to what a real critic happens to have learned.
    """

    def get_sparse_value(self, obs) -> jax.Array:
        num_seqs = obs.goal.seq.reach.shape[0]
        return -jnp.arange(num_seqs, dtype=jnp.float32)


@pytest.fixture(scope="module")
def fallout():
    # FalloutWorld is the only environment with world bits; the rest of `test/curriculum/` has
    # already spent the process-wide `assert_max_traces` budget on other environments.
    declare_new_env_class_traced(Environment.reset)
    declare_new_env_class_traced(Environment.sample_reset)
    return make_shipped_env("FalloutWorld")


def _choose(env, env_params, pins: dict[str, bool]):
    """Reset into a world pinning `pins`, and choose a sequence in it.

    The unnamed six bits are still free, so this is a real draw of a real world, and the type the
    agent sees comes back through `env.world_type` rather than from the pins -- the read path the
    mask depends on.
    """
    care = np.zeros(env.alphabet.num_world_bits, dtype=bool)
    val = np.zeros(env.alphabet.num_world_bits, dtype=bool)
    for prop, hot in pins.items():
        bit = env.alphabet.world_bit_index(prop, "_rad_0_")
        care[bit] = True
        val[bit] = hot

    state, obs = env.reset(
        jax.random.key(0),
        None,
        env_params,
        ResetOptions(world_care=jnp.asarray(care), world_val=jnp.asarray(val)),
    )
    drawn = np.asarray(env.world_type(state))
    assert np.array_equal(drawn[care], val[care]), (
        "the reset did not build the pinned world"
    )

    jldba, seqs = _preprocess_formula(BRANCHING, env)
    agent = AutomatonAgent.instantiate(
        model=_PrefersTheFirst(),  # type: ignore[arg-type]
        vmap_choose_sequences=True,
    )
    # A batch of one environment: `_choose_sequences` maps over a leading axis it shares with the
    # LDBA state, the observation and the world type.
    batched = lambda tree: jax.tree.map(lambda x: x[None, ...], tree)
    care_arr, val_arr = (jnp.asarray(x) for x in env.alphabet.assignment_constraints)
    chosen = agent._choose_sequences(
        jnp.asarray([jldba.initial_state]),
        batched(seqs),
        batched(obs),
        batched(state.pred_inst_params),
        batched(env.world_type(state)),
        care_arr,
        val_arr,
    )
    return jax.tree.map(lambda x: x[0], chosen), seqs, int(jldba.initial_state)


def _index_of(chosen, seqs, initial_state) -> int:
    """Which of the initial state's candidates came back."""
    reach = np.asarray(seqs.reach[initial_state])
    matches = [
        i
        for i in range(reach.shape[0])
        if np.array_equal(reach[i], np.asarray(chosen.reach))
    ]
    assert len(matches) == 1, "candidates are not distinguishable by their reach rows"
    return matches[0]


def test_a_plan_this_world_forbids_is_not_chosen(fallout):
    """Both locations cold: one candidate survives, and it is taken over the critic's pick.

    The critic ranks candidate 0 first and it is not padded, so without the mask it would win.
    """
    env, env_params = fallout
    chosen, seqs, initial_state = _choose(env, env_params, RESTRICTIVE)
    assert _index_of(chosen, seqs, initial_state) == SOLE_SURVIVOR


def test_a_world_that_forbids_nothing_leaves_the_choice_alone(fallout):
    """`_loc_0_` hot: every candidate is realisable, so the critic's ranking stands untouched.

    Without this the previous test would still pass with a mask that rejected everything.
    """
    env, env_params = fallout
    chosen, seqs, initial_state = _choose(env, env_params, PERMISSIVE)
    assert _index_of(chosen, seqs, initial_state) == CRITICS_PICK
