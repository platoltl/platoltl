"""Manually-specified instance parameters: a task pinning `_pos_3_` to a value it states.

`FixedParams` is `(values, mask)` over the predicate's full instance count, with the mask per
dimension, so *which* index is pinned is stated once, by the mask, and never recovered from draw
order. A seam that passed the `j` pinned rows alone would let the sampler concatenate them ahead of
the free draws, putting `_pos_3_`'s value at instance 0 and evaluating a policy against a world
nobody described. A `null` dimension in a config value is left to the draw: a partially pinned
instance is drawn with its pinned dimensions substituted into every candidate, so separation and
any `accept` filter hold on the realised value.

The rest is the two doors a pin has to pass: alphabet-shaped checks (`Alphabet.build_fixed`, in
Python, where the alphabet is in scope) and value-legality checks (`param_sampling._check_fixed`,
traced, at the draw, where the domain's dataset has been attached).
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from omegaconf import OmegaConf

from platoltl.environments.param_sampling import draw_separated, draw_with_pins
from platoltl.environments.predicates import (
    Alphabet,
    Domain,
    FixedParams,
    PredicateSpec,
    counts_from_formulas,
)
from platoltl.environments.registration import counts_for_formulas
from platoltl.utils.hydra_utils import resolve_alphabet_counts

_XY = Domain("xy", dim=2, low=-1.0, high=1.0, tol=0.1, margin=0.0, keepout=0.4)
_RGB = Domain("rgb", dim=3, low=0.0, high=1.0, tol=0.1, margin=0.0, keepout=0.3)
_PREDICATES = (
    PredicateSpec("pos", (_XY,), cap=1),
    PredicateSpec("colour", (_RGB,), cap=1),
)
_BINARY = PredicateSpec("between", (_XY, _XY), cap=1)


def _alphabet(**counts: int) -> Alphabet:
    return Alphabet(_PREDICATES, {"pos": 0, "colour": 0, **counts})


# ------------------------------------------------------------------- placing a pin at its index


def test_a_pin_lands_at_the_instance_it_names():
    """A pin goes to the instance it names: `_pos_3_` is instance 3, not the first row.

    Two pins given out of order, so a draw-order placement shows up as *both* being wrong rather
    than as one coincidence.
    """
    fixed = _alphabet(pos=5).build_fixed({"pos": {3: [0.9, 0.9], 1: [-0.9, -0.9]}})[
        "pos"
    ]
    values = np.asarray(draw_with_pins(jax.random.key(0), _XY, 5, fixed))

    assert values.shape == (5, 2)
    np.testing.assert_allclose(values[3], [0.9, 0.9], atol=1e-6)
    np.testing.assert_allclose(values[1], [-0.9, -0.9], atol=1e-6)
    free = np.delete(values, [1, 3], axis=0)
    assert not np.any(np.isclose(free, [0.9, 0.9]).all(axis=1))


def test_the_free_values_are_separated_from_the_pin_and_from_each_other():
    """The pin seeds the accepted set rather than being pasted in afterwards, so `keepout` holds
    across the pinned/free boundary too -- there is no fixed-vs-free branch in the draw."""
    fixed = _alphabet(pos=4).build_fixed({"pos": {2: [0.0, 0.0]}})["pos"]
    values = np.asarray(draw_with_pins(jax.random.key(1), _XY, 4, fixed))

    dists = np.linalg.norm(values[:, None, :] - values[None, :, :], axis=-1)
    np.fill_diagonal(dists, np.inf)
    assert dists.min() >= _XY.keepout - 1e-6


def test_no_pins_is_the_plain_draw_bit_for_bit():
    """`fixed=None` is the low end of one rule, not a second code path.

    It is also the whole training path: a curriculum samples its formulas, so it has nothing to pin.
    """
    key = jax.random.key(2)
    with_none = draw_with_pins(key, _XY, 4, None)
    plain = draw_separated(key, _XY, 4)
    np.testing.assert_array_equal(np.asarray(with_none), np.asarray(plain))


def test_a_pin_may_address_a_draw_longer_than_the_mask():
    """The real-predicate case: the warehouse stocks more colours than the task names, and the
    named ones are the palette's prefix. So the mask is `count("has")` long while the draw is
    `num_colors` long, and a pin still addresses the instance it names."""
    fixed = _alphabet(colour=2).build_fixed({"colour": {1: [1.0, 0.0, 0.0]}})["colour"]
    palette = np.asarray(draw_with_pins(jax.random.key(3), _RGB, 5, fixed))

    assert palette.shape == (5, 3)
    np.testing.assert_allclose(palette[1], [1.0, 0.0, 0.0], atol=1e-6)


def test_a_mask_longer_than_the_draw_is_rejected():
    """The other direction is nonsense: a pin naming a value the draw never produces."""
    fixed = _alphabet(pos=6).build_fixed({"pos": {5: [0.5, 0.5]}})["pos"]
    with pytest.raises(ValueError, match="a pin must name a value the draw produces"):
        draw_with_pins(jax.random.key(4), _XY, 4, fixed)


def test_a_pin_outside_the_domain_is_refused_at_the_draw():
    """Value legality is the *draw's* door, and it is the same rule a dataset is checked by. It is
    traced, so this surfaces as an `eqx.error_if` at runtime rather than a Python raise."""
    fixed = FixedParams(
        values=((5.0, 5.0), (0.0, 0.0)), mask=((True, True), (False, False))
    )
    with pytest.raises(Exception, match="outside domain 'xy'"):
        jax.block_until_ready(draw_with_pins(jax.random.key(5), _XY, 2, fixed))


def test_a_pin_inside_the_domain_but_outside_the_margin_is_allowed():
    """`margin` shapes a *draw* (keep free values off the wall), so a stated value overrides it.

    Only `low`/`high` bound what a task may name, which is what lets a pin sit out-of-margin on
    purpose to probe OOD behaviour.
    """
    walled = Domain("xy", dim=2, low=-1.0, high=1.0, tol=0.02, margin=0.5, keepout=0.1)
    fixed = FixedParams(
        values=((0.95, 0.95), (0.0, 0.0)), mask=((True, True), (False, False))
    )
    values = np.asarray(draw_with_pins(jax.random.key(6), walled, 2, fixed))

    np.testing.assert_allclose(values[0], [0.95, 0.95], atol=1e-6)
    # The free one still respects the margin it was drawn under.
    assert np.all(np.abs(values[1]) <= 0.5 + 1e-6)


# ------------------------------------------------------------------------------- partial pins


def test_a_null_dimension_is_left_to_the_draw():
    """`[null, 0.0]` pins `y` alone: the realised values carry the pin exactly, while `x` varies
    across seeds -- a draw, not a placeholder."""
    fixed = _alphabet(pos=2).build_fixed({"pos": {0: [None, 0.0]}})["pos"]
    xs = []
    for seed in range(4):
        values = np.asarray(draw_with_pins(jax.random.key(seed), _XY, 2, fixed))
        np.testing.assert_allclose(values[0, 1], 0.0, atol=1e-6)
        assert -1.0 <= values[0, 0] <= 1.0
        xs.append(values[0, 0])
    assert np.std(xs) > 0.0


def test_separation_holds_on_the_realised_values():
    """Two instances pinned to the same `y` can only be separated in `x`, so a draw that tested the
    raw candidates before the overwrite would admit sets that collapse once the pin is applied."""
    fixed = _alphabet(pos=2).build_fixed({"pos": {0: [None, 0.0], 1: [None, 0.0]}})[
        "pos"
    ]
    for seed in range(4):
        values = np.asarray(draw_with_pins(jax.random.key(seed), _XY, 2, fixed))
        np.testing.assert_allclose(values[:, 1], 0.0, atol=1e-6)
        assert abs(values[0, 0] - values[1, 0]) >= _XY.keepout - 1e-6


def test_partial_and_full_pins_coexist():
    fixed = _alphabet(pos=3).build_fixed({"pos": {0: [0.9, 0.9], 2: [None, -0.9]}})[
        "pos"
    ]
    assert fixed.full_indices == (0,)
    assert fixed.partial_indices == (2,)
    values = np.asarray(draw_with_pins(jax.random.key(10), _XY, 3, fixed))
    np.testing.assert_allclose(values[0], [0.9, 0.9], atol=1e-6)
    np.testing.assert_allclose(values[2, 1], -0.9, atol=1e-6)
    dists = np.linalg.norm(values[:, None, :] - values[None, :, :], axis=-1)
    np.fill_diagonal(dists, np.inf)
    assert dists.min() >= _XY.keepout - 1e-6


def test_an_all_null_value_pins_nothing_and_is_rejected():
    with pytest.raises(ValueError, match="null in every dimension"):
        _alphabet(pos=2).build_fixed({"pos": {0: [None, None]}})


def test_a_partial_pin_on_a_dataset_domain_is_refused():
    """The realised value would not be a dataset member, so there is nothing coherent to draw."""
    palette = _RGB.with_dataset(np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]))
    fixed = _alphabet(colour=1).build_fixed({"colour": {0: [None, None, 1.0]}})[
        "colour"
    ]
    with pytest.raises(ValueError, match="Pin the whole value or none of it"):
        draw_with_pins(jax.random.key(11), palette, 1, fixed)


def test_a_pinned_dimension_outside_the_domain_is_refused_at_the_draw():
    """The same door a full pin passes: only the pinned dimensions are judged, at the draw."""
    fixed = _alphabet(pos=1).build_fixed({"pos": {0: [None, 5.0]}})["pos"]
    with pytest.raises(Exception, match="outside domain 'xy'"):
        jax.block_until_ready(draw_with_pins(jax.random.key(12), _XY, 1, fixed))


# ------------------------------------------------------- the alphabet-shaped door: `build_fixed`


def test_build_fixed_is_the_alphabets_full_instance_count_long():
    fixed = _alphabet(pos=4).build_fixed({"pos": {2: [0.1, 0.2]}})

    assert set(fixed) == {"pos"}  # a predicate with no pin is simply a free draw
    assert fixed["pos"].mask == (
        (False, False),
        (False, False),
        (True, True),
        (False, False),
    )
    assert fixed["pos"].indices == (2,)
    assert fixed["pos"].full_indices == (2,)
    assert fixed["pos"].partial_indices == ()
    assert fixed["pos"].values[2] == (0.1, 0.2)


def test_yaml_string_keys_are_read_as_instance_indices():
    """A config's instance keys arrive as strings, and an index is an integer."""
    spec = OmegaConf.create({"pos": {"3": [0.4, 0.5]}})
    assert _alphabet(pos=4).build_fixed(spec)["pos"].indices == (3,)


def test_no_pins_at_all_is_an_empty_mapping():
    assert _alphabet(pos=3).build_fixed(None) == {}
    assert _alphabet(pos=3).build_fixed({}) == {}


def test_pinning_an_undeclared_predicate_is_rejected():
    with pytest.raises(ValueError, match="which is not declared"):
        _alphabet(pos=3).build_fixed({"poss": {0: [0.1, 0.2]}})


def test_pinning_an_instance_the_alphabet_does_not_have_is_rejected():
    """Reachable under `eval.alphabet=declared`, where the counts come from the env rather than
    from the set -- under `formulas` the pin has already been unioned into them."""
    with pytest.raises(ValueError, match="pins _pos_4_, but this alphabet has 3"):
        _alphabet(pos=3).build_fixed({"pos": {4: [0.1, 0.2]}})


def test_a_value_of_the_wrong_width_is_rejected():
    with pytest.raises(ValueError, match="has 3 value"):
        _alphabet(pos=3).build_fixed({"pos": {0: [0.1, 0.2, 0.3]}})


def test_a_non_unary_predicate_cannot_be_pinned():
    """A pin states one value per instance, so there is nothing for it to say about a second slot.
    Refused rather than guessed."""
    alphabet = Alphabet((_BINARY,), {"between": 2})
    with pytest.raises(ValueError, match="which has arity 2"):
        alphabet.build_fixed({"between": {0: [0.1, 0.2]}})


def test_an_instance_key_that_is_not_an_index_is_rejected():
    with pytest.raises(ValueError, match="not an integer"):
        _alphabet(pos=3).build_fixed({"pos": {"first": [0.1, 0.2]}})


def test_a_pins_block_that_is_not_keyed_by_index_is_rejected():
    """The likeliest mis-write: `{pos: [1.0, 0.0]}`, a bare value with no instance to attach to."""
    with pytest.raises(ValueError, match="must map an instance index to a value"):
        _alphabet(pos=3).build_fixed({"pos": [1.0, 0.0]})


# ----------------------------------------------------------- a pin widens the derived alphabet


def test_a_pinned_index_is_unioned_into_the_derived_counts():
    """A set may pin a *distractor* it never refers to -- an obstacle at a stated place -- and an
    alphabet sized off the formulas alone would have no instance for it to be."""
    counts = counts_from_formulas(
        _PREDICATES, ["F _pos_0_"], {"pos": {4: [0.1, 0.2]}, "colour": {0: [1.0, 0, 0]}}
    )
    assert counts == {"pos": 5, "colour": 1}


def test_a_pin_on_an_index_a_formula_already_names_changes_nothing():
    counts = counts_from_formulas(_PREDICATES, ["F _pos_2_"], {"pos": {0: [0.1, 0.2]}})
    assert counts == {"pos": 3, "colour": 0}


def test_a_pin_on_an_undeclared_predicate_is_caught_at_derivation():
    with pytest.raises(ValueError, match="not declared"):
        counts_from_formulas(_PREDICATES, ["F _pos_0_"], {"poss": {0: [0.1, 0.2]}})


def test_the_union_reaches_a_real_environment_through_the_registry():
    """`counts_for_formulas` takes the pins positionally: `**param_overrides` swallows every other
    keyword, so a named parameter would be one env-parameter collision away from silence."""
    assert counts_for_formulas(
        "PosesEnv", ["F _pos_0_"], {"pos": {3: [0.1, 0.2, 0.3]}}
    ) == {"pos": 4, "rot": 0}


def test_resolve_alphabet_counts_grows_the_world_to_hold_the_pins():
    """End to end through the config seam: the set's `fixed_params` is part of its task spec, so
    `eval.alphabet=formulas` sizes the alphabet to the formulas *and* the pins."""
    cfg = OmegaConf.create(
        {
            "env": {"name": "PosesEnv", "alphabet_counts": {"pos": 6}},
            "formulas": ["F _pos_0_"],
            "fixed_params": {"pos": {"2": [0.1, 0.2, 0.3]}},
            "eval": {"alphabet": "formulas"},
        }
    )
    assert resolve_alphabet_counts(cfg, {})[0] == {"pos": 3, "rot": 0}


def test_declared_mode_ignores_the_pins_when_sizing():
    """`declared` restates no number and derives nothing; a pin past the declared count is then the
    `build_fixed` error, which says which of the two knobs is wrong."""
    cfg = OmegaConf.create(
        {
            "env": {"name": "PosesEnv", "alphabet_counts": {"pos": 6}},
            "formulas": ["F _pos_0_"],
            "fixed_params": {"pos": {"2": [0.1, 0.2, 0.3]}},
        }
    )
    assert resolve_alphabet_counts(cfg, {})[0] == {"pos": 6}


# ------------------------------------------------------------------------ through the samplers


def test_the_pins_reach_the_parameters_a_sampler_returns():
    """Through the shipped artificial sampler."""
    from platoltl.alg.common.samplers.pred_inst_sampler import ArtificialPredInstSampler
    from platoltl.environments.poses_env.poses_env import EnvState
    from test.conftest import make_shipped_env

    env, _ = make_shipped_env("PosesEnv")
    fixed = env.alphabet.build_fixed({"pos": {1: [0.5, -0.5, 0.5]}})
    sampler = ArtificialPredInstSampler[EnvState](env.alphabet, EnvState)

    _, params = sampler.sample(jax.random.key(7), fixed)
    positions = np.asarray(env.alphabet.flatten_params(params)).reshape(-1, 3)
    np.testing.assert_allclose(positions[1], [0.5, -0.5, 0.5], atol=1e-6)


def test_the_warehouse_pins_a_colour_the_stock_must_contain():
    """The real-predicate sampler: the named colours are the palette's prefix, so a pin on
    `_has_1_` addresses a longer draw and the world's remaining stock fills the rest."""
    from platoltl.alg.common.samplers.rgb_xy_warehouse_env.pred_inst_sampler import (
        RGBXYWarehouseEnvSampler,
    )
    from test.conftest import make_shipped_env

    env, _ = make_shipped_env("RGBXYWarehouseEnv")
    fixed = env.alphabet.build_fixed({"has": {1: [1.0, 0.0, 0.0]}})
    sampler = RGBXYWarehouseEnvSampler(
        env.alphabet, num_colors=env.alphabet.count("has") + 2, objects_per_color=1
    )

    state, params = sampler.sample(jax.random.key(8), fixed)
    named = np.asarray(params[0].rgb_0)
    np.testing.assert_allclose(named[1], [1.0, 0.0, 0.0], atol=1e-6)
    # The stock is longer than the named prefix, and the pin did not shorten it.
    assert np.asarray(state.object_rgbs).shape[0] == env.alphabet.count("has") + 2


def test_the_pins_survive_being_broadcast_across_a_vmap():
    """How `build_eval_samplers` hands them out: one bank per formula, the pins shared by all of
    them (`in_axes=None`). They are Python tuples exactly so this is a static broadcast rather than
    a batched array -- the pinned *count* has to be concrete for the rejection draw to be traced.
    """
    fixed = _alphabet(pos=3).build_fixed({"pos": {2: [0.3, -0.3]}})
    draw = lambda key, f: draw_with_pins(key, _XY, 3, f["pos"])

    banks = np.asarray(
        jax.vmap(draw, in_axes=(0, None))(jax.random.split(jax.random.key(9), 4), fixed)
    )

    assert banks.shape == (4, 3, 2)
    np.testing.assert_allclose(banks[:, 2], np.tile([0.3, -0.3], (4, 1)), atol=1e-6)
    # Only the pinned instance is shared; the rest of each bank is its own draw.
    assert not np.allclose(banks[0, 0], banks[1, 0])


def test_an_eval_sampler_pins_every_bank_alike():
    """`RandomEvalSampler` is where a formula set's pins arrive, and evaluation is the only place
    they can: an instance index means the same thing across the whole set, so the pins belong to
    the set rather than to a formula within it."""
    from platoltl.alg.common.samplers.eval_sampler import RandomEvalSampler
    from platoltl.alg.common.samplers.reset_sampler import DefaultResetSampler
    from platoltl.environments.environment import ResetOptions
    from platoltl.environments.rgb_zone_env.rgb_zone_env import EnvParams, EnvState
    from test.conftest import rgb_zone_pipeline

    env, env_params, pred_inst_sampler = rgb_zone_pipeline(datasets={"rgb": None})
    unconstrained = jnp.zeros((1, env.alphabet.num_world_bits), dtype=bool)
    pinned_rgb = [0.25, 0.5, 0.75]

    sampler = RandomEvalSampler[EnvState, EnvParams, ResetOptions](
        pred_inst_sampler=pred_inst_sampler,
        reset_sampler=DefaultResetSampler[EnvState, EnvParams, ResetOptions](
            num_samples=1, env=env, env_params=env_params
        ),
        world_care=unconstrained,
        world_val=unconstrained,
        fixed=env.alphabet.build_fixed({"at": {0: pinned_rgb}}),
    )

    for seed in range(3):
        _, params = sampler.sample(jax.random.key(seed))
        values = np.asarray(env.alphabet.flatten_params(params)).reshape(-1, 3)
        np.testing.assert_allclose(values[0], pinned_rgb, atol=1e-6)
