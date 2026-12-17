"""The env alphabet layer: hand-written declarations against the live environments.

The load-bearing test is :func:`test_matches_live_env_alphabet`, which compares against the actual
environment objects rather than transcribed constants. The two envs the general generator does not
reproduce exactly -- RGBZoneEnv (``pointing`` dropped) and FalloutWorld (widened to the free
product) -- are pinned separately below.
"""

import itertools
import math

import jax.numpy as jnp
import numpy as np
import pytest

from platoltl.environments.predicates import (
    MAX_ASSIGNMENTS,
    Alphabet,
    Domain,
    Metric,
    PredicateSpec,
)
from platoltl.ltl.logic.assignment import Assignment

# Domains are declared in each env's *current* column order, so that `to_dense` reproduces today's
# flat params array exactly (see test_dense_layout_matches_shipped_columns).
# `tol`/`keepout` are each env's own, transcribed with the bounds. They do not affect any layout
# these tests check, but a `Domain` cannot be written without a tolerance -- which is the point:
# the space a parameter is drawn from and the distance at which two of its values are the same
# thing are one declaration, not a declaration plus a constant somewhere downstream.
RGB = Domain(
    "rgb", dim=3, low=0.0, high=1.0, tol=0.05, margin=0.0, keepout=0.7
)  # warehouse `has`
RGB_ZONE_AT = Domain("rgb", dim=3, low=0.0, high=1.0, tol=0.25, margin=0.0, keepout=0.7)
XY6 = Domain(
    "pos", dim=2, low=-3.0, high=3.0, tol=0.4, margin=0.0, keepout=1.2
)  # warehouse world_size=6.0
POSES_XYZ = Domain(
    "pos", dim=3, low=-1.0, high=1.0, tol=0.2, margin=0.25, keepout=0.55
)  # poses world_size=2.0, pos_margin=0.25
# The one domain in the repo that is not Euclidean: `tol` and `keepout` are geodesic angles
# between orientations, not distances between Euler triples.
RPY = Domain(
    "rot",
    dim=3,
    low=-jnp.pi,
    high=jnp.pi,
    tol=0.3,
    margin=0.0,
    keepout=0.8,
    metric=Metric.SO3_GEODESIC,
)
# `thr` is a half-space, not a ball, and there is only ever one of it: no tolerance, no keepout.
THRESHOLD = Domain("thr", dim=1, low=0.0, high=1.0, tol=0.0, margin=0.0)
CELL = Domain(
    "coord", dim=2, low=0.0, high=20.0, tol=0.0, margin=0.0, keepout=1.0
)  # fallout grid_size=21


def _alphabet(predicates, counts) -> Alphabet:
    return Alphabet(predicates, counts)


def _counts_of(alphabet: Alphabet) -> dict[str, int]:
    """The counts to hand the live env, so both sides are over the same alphabet size.

    Counts are task spec now, not an env property, so there is nothing left to cross-check them
    against -- what these tests still compare is `predicate_specs`: domains, caps and order.
    """
    return {
        pred.name: n
        for pred, n in zip(alphabet.predicates, alphabet.counts, strict=True)
    }


# (name, alphabet, shipped propositions, shipped assignment count)
ENV_DECLARATIONS = {
    # Both caps are `num_bodies`, which is 1 in the shipped params.
    "PosesEnv": (
        _alphabet(
            [
                PredicateSpec("pos", (POSES_XYZ,), cap=1),
                PredicateSpec("rot", (RPY,), cap=1),
            ],
            {"pos": 8, "rot": 8},
        ),
        tuple(f"_pos_{i}_" for i in range(8)) + tuple(f"_rot_{i}_" for i in range(8)),
        81,
    ),
    "RGBXYWarehouseEnv": (
        _alphabet(
            [PredicateSpec("has", (RGB,), cap=2), PredicateSpec("xy", (XY6,), cap=1)],
            {"has": 4, "xy": 4},
        ),
        tuple(f"_has_{i}_" for i in range(4)) + tuple(f"_xy_{i}_" for i in range(4)),
        55,
    ),
}

# --- the two envs whose shipped list the general generator deliberately does NOT reproduce ---

# RGBZoneEnv: `pointing` is deleted entirely (never used or planned), leaving `at` alone, which is
# genuinely cap-1 (disjoint colour balls: rgb_tol 0.25 < half the 0.7 palette separation). The
# shipped list happens to already be singletons+empty, so this one matches as a set.
RGB_ZONE = _alphabet([PredicateSpec("at", (RGB_ZONE_AT,), cap=1)], {"at": 4})

# FalloutWorld: shipped list is 5 (singletons + empty); the general product gives 2 x 4 = 8. The
# env can genuinely emit {loc_i, rad} -- its `compute_propositions` suppresses the label and its
# world generation clears the radiation field to 0.0 at every location to keep inside the narrow
# list. Widening is correct for the automaton universe but makes `rad & loc_i` a sampleable,
# dynamically-infeasible curriculum task, which is why FalloutWorld goes out of service until its
# deferred revamp (decision 29).
FALLOUT = _alphabet(
    [PredicateSpec("rad", (THRESHOLD,), cap=1), PredicateSpec("loc", (CELL,), cap=1)],
    {"rad": 1, "loc": 3},
)

# What FalloutWorld's hand-written class-level property listed before it was migrated. Kept as the
# historical record behind `test_fallout_widens_from_five_to_eight`; nothing derives from it.
FALLOUT_SHIPPED_ASSIGNMENTS = 5
# 2 (rad) x 4 (loc), the free product -- the intended widening.
FALLOUT_DERIVED_ASSIGNMENTS = 8
# thr (1) + coord (2), matching the hand-written column layout.
FALLOUT_TOTAL_PARAM_DIM = 3

ENV_DECLARATIONS_ALPHABETS = {k: v[0] for k, v in ENV_DECLARATIONS.items()}


def _live_alphabets() -> dict[str, Alphabet]:
    return dict(ENV_DECLARATIONS_ALPHABETS) | {
        "RGBZoneEnv": RGB_ZONE,
        "FalloutWorld": FALLOUT,
    }


@pytest.mark.parametrize("env_name", sorted(_live_alphabets()))
def test_matches_live_env_alphabet(env_name: str) -> None:
    """Compare the declaration against the real env object, not against transcribed constants.

    This was the Phase A gate against the *unmigrated* envs, where FalloutWorld was a pinned
    expected diff. The environments now derive their alphabets from this same machinery, so the
    diff is closed and every env matches -- what the test guards from here is that a hand-written
    declaration and the live environment cannot drift apart.
    """
    import platoltl

    alphabet = _live_alphabets()[env_name]
    env, _ = platoltl.make(env_name, _counts_of(alphabet))

    assert alphabet.propositions == env.propositions
    assert set(alphabet.assignments) == set(env.assignments)
    assert len(alphabet.assignments) == len(env.assignments)


def test_warehouse_matches_live_env_in_order_too() -> None:
    """The alphabet reproduces the env's shipped assignment list element for element.

    Warehouse's shipped property is a nested loop over (has-subsets) x (xy-subsets), i.e. the free
    product in declaration order, so nothing keyed by assignment index shifts here.
    """
    import platoltl

    alphabet = _live_alphabets()["RGBXYWarehouseEnv"]
    env, _ = platoltl.make("RGBXYWarehouseEnv", _counts_of(alphabet))
    assert alphabet.assignments == env.assignments


@pytest.mark.parametrize("env_name", sorted(ENV_DECLARATIONS))
def test_reproduces_shipped_alphabet(env_name: str) -> None:
    alphabet, shipped_props, shipped_num_assignments = ENV_DECLARATIONS[env_name]
    assert alphabet.propositions == shipped_props
    assert len(alphabet.assignments) == shipped_num_assignments
    # No duplicates, and every assignment is over declared propositions.
    seen = {a.true_propositions for a in alphabet.assignments}
    assert len(seen) == shipped_num_assignments
    for assignment in alphabet.assignments:
        assert assignment.true_propositions <= set(shipped_props)


def test_warehouse_reproduces_shipped_assignment_order() -> None:
    """Warehouse is the first env migrated, so its order is reproduced exactly, not just its set.

    The shipped property is a nested loop over (has-subsets) x (xy-subsets), which is precisely the
    free product in declaration order -- so the generated list is element-for-element identical and
    nothing keyed by assignment index shifts.
    """
    alphabet, _, _ = ENV_DECLARATIONS["RGBXYWarehouseEnv"]
    has_props = [f"_has_{i}_" for i in range(4)]
    xy_props = [f"_xy_{i}_" for i in range(4)]
    has_states = (
        [frozenset()]
        + [frozenset({p}) for p in has_props]
        + [frozenset({a, b}) for a, b in itertools.combinations(has_props, 2)]
    )
    xy_states = [frozenset()] + [frozenset({p}) for p in xy_props]
    shipped = tuple(Assignment(hs | xs) for hs in has_states for xs in xy_states)
    assert alphabet.assignments == shipped


def test_rgb_zone_matches_as_a_set_once_pointing_is_dropped() -> None:
    shipped = [Assignment(frozenset({f"_at_{i}_"})) for i in range(4)]
    shipped.append(Assignment(frozenset()))
    assert set(RGB_ZONE.assignments) == set(shipped)


def test_fallout_widens_from_five_to_eight() -> None:
    """Pinned expected diff: the free product admits {loc_i, rad}, which the shipped list omitted."""
    assert FALLOUT.propositions == ("_rad_0_", "_loc_0_", "_loc_1_", "_loc_2_")
    assert len(FALLOUT.assignments) == FALLOUT_DERIVED_ASSIGNMENTS
    assert Assignment(frozenset({"_rad_0_", "_loc_1_"})) in FALLOUT.assignments
    # `_rad_` is respelled `_rad_0_`: the `_<type>_` singleton form is retired for one uniform rule.
    assert "_rad_" not in FALLOUT.propositions


# The flat `(num_propositions, total_param_dim)` array every env and its sampler hand-wrote before
# the alphabet layer existed, transcribed here per env as `{slot: (start, stop)}`. The four flat
# baseline paths still ravel this whole array, so it is pinned against the *live* environments, and
# the expected array below is built from these literals rather than from `dense_columns` -- reading
# the layout back out of the thing under test would assert nothing.
SHIPPED_DENSE_COLUMNS = {
    "FalloutWorld": {"thr_0": (0, 1), "coord_0": (1, 3)},
    "RGBXYWarehouseEnv": {"rgb_0": (0, 3), "pos_0": (3, 5)},
    "PosesEnv": {"pos_0": (0, 3), "rot_0": (3, 6)},
    "RGBZoneEnv": {"rgb_0": (0, 3)},
}


@pytest.mark.parametrize("env_name", sorted(SHIPPED_DENSE_COLUMNS))
def test_dense_layout_matches_shipped_columns(env_name: str) -> None:
    """`to_dense` reproduces each live env's flat params array, from fixed inputs.

    One predicate's block of rows carries its own columns and zeros everywhere else, so a baseline
    that ravels the array sees the numbers in the layout `SHIPPED_DENSE_COLUMNS` declares.
    """
    import platoltl
    from test.conftest import shipped_alphabet_counts

    columns = SHIPPED_DENSE_COLUMNS[env_name]
    width = max(stop for _, stop in columns.values())
    env, _ = platoltl.make(env_name, shipped_alphabet_counts()[env_name])
    alphabet = env.alphabet

    assert alphabet.dense_columns == columns
    assert alphabet.total_param_dim == width

    # A distinct ramp per slot, so a swapped block or a transposed row cannot go unnoticed.
    blocks, rows, offset = {}, [], 0.0
    for pred, count in zip(alphabet.predicates, alphabet.counts, strict=True):
        slots = {}
        for slot, domain in zip(pred.slot_names, pred.args, strict=True):
            slots[slot] = offset + jnp.arange(count * domain.dim, dtype=float).reshape(
                count, domain.dim
            )
            offset += 100.0
        blocks[pred.name] = slots
        block = jnp.zeros((count, width))
        for slot, values in slots.items():
            start, stop = columns[slot]
            block = block.at[:, start:stop].set(values)
        rows.append(block)

    dense = alphabet.to_dense(alphabet.build_params(**blocks))
    assert dense.shape == (len(alphabet.propositions), width)
    assert jnp.array_equal(dense, jnp.concatenate(rows, axis=0))


def test_warehouse_dense_columns_are_todays_layout() -> None:
    """has -> cols 0:3 (r,g,b), xy -> cols 3:5 (x,y): exactly `total_param_dim = 5` as shipped."""
    alphabet, _, _ = ENV_DECLARATIONS["RGBXYWarehouseEnv"]
    assert alphabet.dense_columns == {"rgb_0": (0, 3), "pos_0": (3, 5)}

    rgbs = jnp.arange(12.0).reshape(4, 3) / 12.0
    centers = jnp.arange(8.0).reshape(4, 2)
    params = alphabet.build_params(has={"rgb_0": rgbs}, xy={"pos_0": centers})
    dense = alphabet.to_dense(params)

    # The layout the env and its sampler both hand-write today.
    shipped = jnp.concatenate(
        [
            jnp.zeros((4, 5)).at[:, :3].set(rgbs),
            jnp.zeros((4, 5)).at[:, 3:5].set(centers),
        ],
        axis=0,
    )
    assert jnp.array_equal(dense, shipped)


def test_fallout_dense_columns_are_todays_layout() -> None:
    """thr -> col 0, coord -> cols 1:3, matching `params[0, 0]` / `params[1:, 1:]` as hand-written."""
    assert FALLOUT.dense_columns == {"thr_0": (0, 1), "coord_0": (1, 3)}
    assert FALLOUT.total_param_dim == FALLOUT_TOTAL_PARAM_DIM


def test_params_round_trip_through_dense_and_normalize() -> None:
    alphabet, _, _ = ENV_DECLARATIONS["RGBXYWarehouseEnv"]
    rgbs = jnp.array([[0.0, 0.5, 1.0]] * 4)
    centers = jnp.array([[-3.0, 3.0]] * 4)
    params = alphabet.build_params(has={"rgb_0": rgbs}, xy={"pos_0": centers})

    assert params.has.rgb_0.shape == (4, 3)
    assert params.xy.pos_0.shape == (4, 2)

    norm = alphabet.normalize(params)
    # rgb in [0,1] -> [-1,1]; pos in [-3,3] -> [-1,1]
    assert jnp.allclose(norm.has.rgb_0, jnp.array([[-1.0, 0.0, 1.0]] * 4))
    assert jnp.allclose(norm.xy.pos_0, jnp.array([[-1.0, 1.0]] * 4))


def test_params_type_is_memoised_so_treedefs_compare_equal() -> None:
    """Two independently-built alphabets must yield the SAME container class.

    A freshly-generated class per construction would make structurally identical pytrees compare
    unequal by treedef, which breaks tree ops against the curriculum's rebuilt template and across
    the several independent env constructions in a process.
    """
    a = Alphabet([PredicateSpec("has", (RGB,), cap=2)], {"has": 3})
    b = Alphabet([PredicateSpec("has", (RGB,), cap=2)], {"has": 3})
    assert a.params_type is b.params_type
    assert a.arg_types == b.arg_types

    import jax

    pa = a.build_params(has={"rgb_0": jnp.zeros((3, 3))})
    pb = b.build_params(has={"rgb_0": jnp.ones((3, 3))})
    assert jax.tree.structure(pa) == jax.tree.structure(pb)


def test_slot_names_are_uniformly_suffixed() -> None:
    """`on(obj, obj)` is the case a shared row space could not express.

    The suffix is unconditional, so a slot's name never depends on its siblings: giving `on` a
    second `obj` cannot rename `holding`'s slot, and the k-th `obj` argument of any predicate
    shares one dense column block.
    """
    obj = Domain("obj", dim=3, low=-1.0, high=1.0, tol=0.1, margin=0.0)
    spec = PredicateSpec("on", (obj, obj), cap=1)
    assert spec.slot_names == ("obj_0", "obj_1")

    holding = PredicateSpec("holding", (obj,), cap=1)
    assert holding.slot_names == ("obj_0",)

    alphabet = Alphabet([holding, spec], {"holding": 2, "on": 4})
    params = alphabet.build_params(
        holding={"obj_0": jnp.zeros((2, 3))},
        on={"obj_0": jnp.ones((4, 3)), "obj_1": jnp.full((4, 3), 2.0)},
    )
    # No shared row space: `on`'s third instance is one index into both of its slots.
    assert jnp.array_equal(params.on.obj_0[2], jnp.ones(3))
    assert jnp.array_equal(params.on.obj_1[2], jnp.full(3, 2.0))
    # `holding.obj_0` reuses `on.obj_0`'s block rather than claiming a third one.
    assert alphabet.dense_columns == {"obj_0": (0, 3), "obj_1": (3, 6)}
    # Two blocks, not three: `holding` contributes no block of its own.
    assert alphabet.total_param_dim == 2 * obj.dim


def test_appending_an_argument_does_not_renumber_existing_slots() -> None:
    """Slot names are suffixed uniformly, so a predicate's existing slots keep their names.

    A rule that suffixed only when a domain repeats would rename the first slot from `obj` to
    `obj_0` the moment a second `obj` argument is appended.
    """
    obj = Domain("obj", dim=2, low=-1.0, high=1.0, tol=0.1, margin=0.0)
    surface = Domain("surface", dim=2, low=-1.0, high=1.0, tol=0.1, margin=0.0)

    assert PredicateSpec("on", (obj,), cap=1).slot_names == ("obj_0",)
    assert PredicateSpec("on", (obj, obj), cap=1).slot_names == ("obj_0", "obj_1")
    # The index counts arguments sharing a domain, not absolute position, so an appended argument
    # of a DIFFERENT domain also leaves the existing numbering alone.
    assert PredicateSpec("on", (obj, surface), cap=1).slot_names == (
        "obj_0",
        "surface_0",
    )
    assert PredicateSpec("on", (obj, obj, surface), cap=1).slot_names == (
        "obj_0",
        "obj_1",
        "surface_0",
    )


# --- validation: the failures this declaration is meant to make impossible ------------------


def test_rejects_two_domains_sharing_a_name() -> None:
    position = Domain("v", dim=2, low=-1.0, high=1.0, tol=0.1, margin=0.0)
    velocity = Domain("v", dim=2, low=-5.0, high=5.0, tol=0.1, margin=0.0)
    with pytest.raises(ValueError, match="named 'v'"):
        Alphabet(
            [
                PredicateSpec("at", (position,), cap=1),
                PredicateSpec("moving", (velocity,), cap=1),
            ],
            {"at": 2, "moving": 2},
        )


def test_rejects_counts_that_do_not_name_the_predicates() -> None:
    with pytest.raises(ValueError, match="missing=\\['xy'\\]"):
        Alphabet(
            [PredicateSpec("has", (RGB,), cap=2), PredicateSpec("xy", (XY6,), cap=1)],
            {"has": 4},
        )
    with pytest.raises(ValueError, match="unknown=\\['pointing'\\]"):
        Alphabet([PredicateSpec("at", (RGB,), cap=1)], {"at": 4, "pointing": 4})


def test_rejects_unbounded_capacity() -> None:
    """`cap = n` is 2**n, which sizes assignments_array, the closure table and the min-DNF search."""
    with pytest.raises(ValueError, match=f"limit {MAX_ASSIGNMENTS}"):
        Alphabet([PredicateSpec("pos", (POSES_XYZ,), cap=20)], {"pos": 20})


def test_rejects_mis_shaped_parameter_blocks() -> None:
    alphabet, _, _ = ENV_DECLARATIONS["RGBXYWarehouseEnv"]
    with pytest.raises(ValueError, match=r"has\.rgb_0: expected shape \(4, 3\)"):
        alphabet.build_params(
            has={"rgb_0": jnp.zeros((3, 4))}, xy={"pos_0": jnp.zeros((4, 2))}
        )


def test_rejects_bad_domain_range() -> None:
    with pytest.raises(ValueError, match="high=0.0 <= low=1.0"):
        Domain("bad", dim=1, low=1.0, high=0.0, tol=0.1, margin=0.0)


def test_rejects_negative_tolerance() -> None:
    with pytest.raises(ValueError, match="tol must be >= 0"):
        Domain("bad", dim=1, low=0.0, high=1.0, tol=-0.1, margin=0.0)


def test_rejects_a_keepout_that_does_not_clear_two_tolerance_balls() -> None:
    """The invariant that could not be stated while the two lived in different files.

    ``tol`` is the radius of the ball around a parameter within which the proposition is true;
    ``keepout`` is the distance between two parameters. At ``keepout <= 2 * tol`` the balls touch,
    so one state satisfies two instances at once and the environment's ``cap`` is a lie. Every
    environment shipped a pair that cleared this, and none of them said so anywhere.
    """
    with pytest.raises(ValueError, match="keepout"):
        Domain("bad", dim=1, low=0.0, high=1.0, tol=0.3, margin=0.0, keepout=0.6)
    # Strictly greater: exactly-touching balls are already a shared boundary state.
    Domain("ok", dim=1, low=0.0, high=1.0, tol=0.3, margin=0.0, keepout=0.61)


def test_a_keepout_is_demanded_only_where_two_values_meet() -> None:
    """``keepout=None`` is not "zero separation" -- it is a domain that never has to separate
    anything, and it fails at the call that asks it to rather than at declaration."""
    solo = Domain("solo", dim=1, low=0.0, high=1.0, tol=0.1, margin=0.0)
    assert solo.keepout is None
    assert solo.require_keepout(0) == 0.0
    assert solo.require_keepout(1) == 0.0
    with pytest.raises(ValueError, match="keepout"):
        solo.require_keepout(2)

    separable = Domain(
        "separable", dim=1, low=0.0, high=1.0, tol=0.1, margin=0.0, keepout=0.5
    )
    assert separable.require_keepout(1) == 0.0
    assert separable.require_keepout(2) == separable.keepout


def test_margin_is_the_fraction_of_each_axis_a_draw_keeps_clear() -> None:
    """``margin=0.25`` is the middle 75%, taken symmetrically -- a fraction, not a distance.

    Fractional because the quantity is "keep off the walls", and every environment that wrote it
    absolutely wrote a different number for the same intent: 0.8 as a multiplier in one file, 0.833
    as a lattice offset in another, for the same wall.
    """
    domain = Domain("pos", dim=2, low=-2.0, high=6.0, tol=0.1, margin=0.25)
    # Extent 8, so 2 removed in total, 1 from each end.
    assert domain.draw_low == (-1.0, -1.0)
    assert domain.draw_high == (5.0, 5.0)
    # And the feasible range is untouched: the margin is about drawing, not about what is allowed.
    assert domain.low == (-2.0, -2.0)
    assert domain.high == (6.0, 6.0)


def test_a_margin_may_be_declared_per_axis_and_per_face() -> None:
    """A box whose faces are not alike -- a workspace whose floor face reaches lower than its
    sides -- needs one fraction per face, and a scalar must keep meaning what it meant."""
    scalar = Domain("pos", dim=2, low=0.0, high=4.0, tol=0.1, margin=0.5)
    per_axis = Domain("pos", dim=2, low=0.0, high=4.0, tol=0.1, margin=[0.5, 0.0])
    per_face = Domain(
        "pos", dim=2, low=0.0, high=4.0, tol=0.1, margin=[(0.25, 0.25), (0.0, 0.0)]
    )

    # A face fraction is of the whole extent, so the scalar 0.5 is the pair (0.25, 0.25).
    assert scalar.margin == ((0.25, 0.25), (0.25, 0.25))
    assert per_axis.draw_low == (1.0, 0.0)
    assert per_axis.draw_high == (3.0, 4.0)
    assert per_face.margin == per_axis.margin
    assert per_face.draw_low == per_axis.draw_low

    asymmetric = Domain(
        "pos", dim=1, low=0.0, high=4.0, tol=0.1, margin=[(0.75, 0.125)]
    )
    assert asymmetric.draw_low == (3.0,)
    assert asymmetric.draw_high == (3.5,)


def test_a_zero_margin_leaves_the_draw_region_equal_to_the_domain() -> None:
    """The value a periodic domain, a colour space and an integral world grid all take -- for three
    different reasons, which is why it is required rather than defaulted."""
    domain = Domain("rgb", dim=3, low=0.0, high=1.0, tol=0.05, margin=0.0)
    assert domain.draw_low == domain.low
    assert domain.draw_high == domain.high


def test_an_integral_margin_rounds_inward_and_is_resolved_once() -> None:
    """The declared-vs-realised trap, pre-empted.

    A quarter margin on ``[0, 20]`` asks for ``[2.5, 17.5]``, whose ends hold no lattice points. If
    every draw re-derived the region from the fraction it would round outward or land off-lattice;
    resolving it once, inward, means the realised region is ``[3, 17]`` and nothing downstream can
    disagree about which box it drew from.
    """
    domain = Domain(
        "cell", dim=1, low=0.0, high=20.0, tol=0.5, margin=0.25, integral=True
    )
    assert domain.draw_low == (3.0,)
    assert domain.draw_high == (17.0,)


def test_a_margin_that_leaves_nothing_to_draw_from_raises() -> None:
    """Rather than silently handing back less margin than was asked for."""
    with pytest.raises(ValueError, match="nothing"):
        # [0, 3] inset to [1.2, 1.8]: no lattice point inside, so there is nothing to draw.
        Domain("cell", dim=1, low=0.0, high=3.0, tol=0.1, margin=0.8, integral=True)
    with pytest.raises(ValueError, match="margin face fractions"):
        Domain("pos", dim=1, low=0.0, high=1.0, tol=0.1, margin=1.0)
    with pytest.raises(ValueError, match="margin face fractions"):
        Domain("pos", dim=1, low=0.0, high=1.0, tol=0.1, margin=-0.1)
    with pytest.raises(ValueError, match="margin face fractions"):
        Domain("pos", dim=1, low=0.0, high=1.0, tol=0.1, margin=[(0.6, 0.4)])


def test_a_margin_does_not_restrict_what_a_task_may_name() -> None:
    """``margin`` narrows the draw bounds, not ``low``/``high``.

    A wall-adjacent value stays feasible -- the labeller reports it, the policy can reach it -- so
    pinning one at evaluation is an out-of-distribution test rather than an error.
    """
    domain = Domain("pos", dim=1, low=-1.0, high=1.0, tol=0.1, margin=0.25)
    wall = np.array([[0.95]])
    assert domain.draw_high == (0.75,)
    # Accepted as a dataset value, and as a normalisation input, despite being past the margin.
    np.testing.assert_allclose(domain.with_dataset(wall).dataset_array, wall, atol=1e-6)
    assert float(domain.normalize(jnp.asarray([1.0]))[0]) == pytest.approx(1.0)


def test_prop_slice_is_contiguous_per_predicate() -> None:
    alphabet, props, _ = ENV_DECLARATIONS["RGBXYWarehouseEnv"]
    assert alphabet.prop_slice("has") == slice(0, 4)
    assert alphabet.prop_slice("xy") == slice(4, 8)
    assert alphabet.propositions_for("xy") == props[4:]
    with pytest.raises(KeyError, match="pointing"):
        alphabet.prop_slice("pointing")


# --------------------------------------------------------------------------------------------
# Metric -- a domain's distance is its own, not a global assumption
# --------------------------------------------------------------------------------------------


def _rot_domain(**kwargs) -> Domain:
    """An SO(3) domain over RPY triples, defaulting to the shipped `rot` tolerance and keepout."""
    return Domain(
        "rot",
        dim=3,
        low=-math.pi,
        high=math.pi,
        metric=Metric.SO3_GEODESIC,
        **{"tol": 0.3, "margin": 0.0, "keepout": 0.8, **kwargs},
    )


def test_euclidean_is_the_default_metric() -> None:
    """Every domain that predates the metric keeps its meaning untouched."""
    assert (
        Domain("pos", dim=2, low=-1.0, high=1.0, tol=0.1, margin=0.0).metric
        is Metric.EUCLIDEAN
    )


def test_geodesic_distance_closes_the_rpy_seam() -> None:
    """The whole reason the metric exists.

    Yaw ``+pi`` and yaw ``-pi`` are the *same* orientation. Measured as a norm on RPY triples they
    are ``2 * pi`` apart -- the largest distance the space admits -- so a separation test would
    happily place two "distinct" targets on top of each other, and a tolerance test would call an
    agent that is exactly on target maximally far from it.
    """
    rot = _rot_domain()
    near_pi = jnp.array([0.0, 0.0, math.pi - 1e-4])
    near_minus_pi = jnp.array([0.0, 0.0, -math.pi + 1e-4])

    assert float(rot.distance(near_pi, near_minus_pi)) == pytest.approx(2e-4, abs=1e-5)
    # What the Euclidean reading would have said, for contrast.
    assert float(jnp.linalg.norm(near_pi - near_minus_pi)) == pytest.approx(
        2 * math.pi, abs=1e-3
    )


def test_geodesic_distance_is_bounded_by_pi_and_broadcasts() -> None:
    rot = _rot_domain()
    others = jnp.array(
        [[0.0, 0.0, 0.0], [math.pi, 0.0, 0.0], [0.0, math.pi, 0.0], [1.0, -2.0, 3.0]]
    )
    dists = rot.distance(others, jnp.array([0.0, 0.0, 0.0]))
    assert dists.shape == (4,)
    assert float(dists[0]) == pytest.approx(0.0, abs=1e-6)
    assert bool(jnp.all(dists <= math.pi + 1e-6))


def test_geodesic_domain_must_be_three_dimensional() -> None:
    """The metric reads its argument as roll, pitch, yaw, so the width is not free."""
    with pytest.raises(ValueError, match="dim must be 3"):
        Domain(
            "rot",
            dim=4,
            low=-math.pi,
            high=math.pi,
            tol=0.3,
            margin=0.0,
            metric=Metric.SO3_GEODESIC,
        )


def test_geodesic_rejects_a_separation_no_two_orientations_can_achieve() -> None:
    """Unreachable rather than merely strict: past ``pi`` the rejection loop would spin to
    exhaustion and report a pool problem the caller does not have."""
    with pytest.raises(ValueError, match="exceeds pi"):
        _rot_domain(tol=0.3, keepout=math.pi + 0.01)
    # At exactly pi it is satisfiable -- by an antipodal pair, and only by one.
    assert _rot_domain(tol=0.3, keepout=math.pi).keepout == pytest.approx(math.pi)


def test_geodesic_rejects_a_tolerance_that_swallows_the_whole_group() -> None:
    with pytest.raises(ValueError, match="at least pi"):
        _rot_domain(tol=math.pi, keepout=None)


def test_geodesic_domains_still_obey_the_two_ball_invariant() -> None:
    with pytest.raises(ValueError, match="keepout"):
        _rot_domain(tol=0.5, keepout=1.0)
