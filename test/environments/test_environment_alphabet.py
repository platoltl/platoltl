"""Every environment derives its alphabet from its ``Alphabet`` declaration, with no second copy.

Propositions, assignments and parameter layout all come from the declaration, so there is nothing
for a hand-written list to drift against. Two spellings are pinned here rather than assumed:
FalloutWorld writes ``_rad_0_``, and the empty assignment sorts first.

The load-bearing test is :func:`test_absent_assignment_raises`. ``map_assignment_to_index`` is an
``argmax``, which returns 0 — the *empty* assignment — when nothing matches, so an alphabet that
under-approximates what its environment can emit reads as "nothing holds": the automaton never
advances, with no error and no NaN to notice.
"""

import jax.numpy as jnp
import pytest

from platoltl.environments import environment as environment_module
from platoltl.environments.fallout_world.fallout_world import FalloutWorld
from platoltl.environments.poses_env.poses_env import PosesEnv
from platoltl.environments.predicates import Alphabet, Domain, PredicateSpec
from platoltl.environments.rgb_xy_warehouse_env.rgb_xy_warehouse_env import (
    RGBXYWarehouseEnv,
)
from platoltl.environments.rgb_zone_env.rgb_zone_env import RGBZoneEnv
from platoltl.ltl.logic.assignment import Assignment
from test.conftest import make_shipped_env

ENV_CLASSES = (
    PosesEnv,
    RGBZoneEnv,
    RGBXYWarehouseEnv,
    FalloutWorld,
)

# These pin the shipped declaration, so a count or `cap` moving by accident fails here.
EXPECTED_ASSIGNMENT_COUNTS = {
    # 1 + 5 + 5 + 25: one body, so no two `pos` (or two `rot`) hold together, but every cross-type
    # pair does.
    "PosesEnv": 36,
    "RGBZoneEnv": 5,
    "RGBXYWarehouseEnv": 55,
    # 2n+2 for n locs: {}, each `_loc_i_`, `_rad_0_`, and each `_rad_0_ & _loc_i_` -- the free
    # product admits the conjunction, which is reachable.
    "FalloutWorld": 14,
}


def _env_id(cls) -> str:
    return cls.__name__


@pytest.fixture(scope="module", params=ENV_CLASSES, ids=_env_id)
def env(request):
    # Built over the counts the environment actually ships with, so `EXPECTED_ASSIGNMENT_COUNTS`
    # pins the shipped alphabet rather than one this test invented.
    return make_shipped_env(request.param.__name__)[0]


def test_assignments_come_from_the_alphabet(env) -> None:
    """No environment overrides `assignments` any more; the base class reads the alphabet."""
    assert env.assignments is env.alphabet.assignments
    assert env.propositions == env.alphabet.propositions
    assert env.total_param_dim == env.alphabet.total_param_dim
    assert len(env.assignments) == EXPECTED_ASSIGNMENT_COUNTS[env.name]


def test_every_assignment_maps_back_to_its_own_index(env) -> None:
    """The round trip the wrappers depend on, for every row rather than a sampled few."""
    for i, row in enumerate(env.assignments_array):
        assert int(env.map_assignment_to_index(row)) == i


def test_empty_assignment_is_row_zero(env) -> None:
    """Row 0 is what a failed `argmax` returns, so it must mean "nothing holds".

    Otherwise an unrecognised assignment claims a proposition is true rather than claiming none are.
    """
    assert env.assignments[0] == Assignment(frozenset())
    assert bool(jnp.all(env.assignments_array[0] == -1))


def test_absent_assignment_raises(env) -> None:
    """An assignment outside the set must fail loudly rather than silently read as row 0."""
    absent = -jnp.ones(len(env.propositions), dtype=jnp.int32)
    # Two propositions of the *same* predicate held at once, one past its declared capacity. Every
    # environment has a predicate with at least cap+1 instances, so this is uniformly constructible.
    over_cap = None
    for spec, count in zip(env.alphabet.predicates, env.alphabet.counts, strict=True):
        if count > spec.cap:
            start = env.alphabet.prop_slice(spec.name).start
            over_cap = list(range(start, start + spec.cap + 1))
            break
    assert over_cap is not None, f"{env.name}: no predicate to overfill"
    absent = absent.at[: len(over_cap)].set(jnp.array(over_cap, dtype=jnp.int32))

    # Outside `filter_jit` equinox re-raises its runtime error as a plain `ValueError`, so this
    # matches on the message rather than on a type that only exists inside a traced call.
    with pytest.raises(ValueError, match="not in the environment"):
        env.map_assignment_to_index(absent)


def test_the_check_is_on_by_default() -> None:
    """It guards a silent failure on the per-step path, so the default has to be the safe one."""
    assert environment_module.CHECK_ASSIGNMENTS is True


def test_supply_is_validated_against_env_params() -> None:
    """The bound is joint — the alphabet asks, the env params supply — so only the env can check it.

    `supply` is not `cap`: `cap` is how many instances hold at one instant (it sizes the
    assignment set), `supply` is how many exist in the alphabet at all. `rad` has both equal to 1,
    which is precisely the coincidence that makes conflating them look correct.
    """
    alphabet = Alphabet(
        [
            PredicateSpec(
                "has",
                (
                    Domain(
                        "rgb",
                        dim=3,
                        low=0.0,
                        high=1.0,
                        tol=0.25,
                        margin=0.0,
                        keepout=0.7,
                    ),
                ),
                cap=2,
                supply="num_colors",
            )
        ],
        {"has": 5},
    )
    params = RGBXYWarehouseEnv.make_params()
    assert params.num_colors < 5
    with pytest.raises(ValueError, match="num_colors"):
        alphabet.validate_supply(params)
