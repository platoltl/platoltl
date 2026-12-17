"""Tests for the generic predicate-instance parameter sampling primitives.

These cover the two properties the alphabet overhaul introduces and that nothing downstream
re-derives: that a draw honours parameters already pinned by the task, and that an infeasible
separation constraint *fails* instead of quietly returning a world that violates it.

The separation and the candidate values are the domain's, not arguments. Every test here
therefore names both by building the `Domain` they are properties of -- `Domain.with_dataset` for
the palette, the `keepout` field for the separation. A test that could pass a different separation,
or a different set of values, than the domain declares would be testing a signature this layer
exists to abolish. (It could, until recently: the palette arrived as a ``pool`` argument beside a
``domain`` fetched separately, which is one restriction with two authors.)
"""

import itertools
import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from platoltl.environments.datasets import FarthestPoints
from platoltl.environments.param_sampling import (
    apply_domain_offset,
    sample_separated,
    sample_separated_uniform,
)
from platoltl.environments.predicates import Domain, Metric
from platoltl.utils.rotation import geodesic_angle, rpy_to_quat

OFFSET = 0.25
WORLD_HALF = 3.0
MARGIN = 0.25


def _grid(steps: int = 5, dim: int = 3) -> np.ndarray:
    """The coarse per-channel grid the environment config samplers draw palettes from."""
    axes = [np.linspace(0.0, 1.0, steps)] * dim
    return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, dim)


# The unit cube's corners: every corner has a partner a face diagonal (1.41) away, and every one is
# 0.87 from the centre.
_CORNERS = np.array(list(itertools.product([0.0, 1.0], repeat=3)))

# Comfortably satisfiable on the 5-step rgb grid.
KEEPOUT = 0.5
RGB = Domain("rgb", 3, 0.0, 1.0, tol=0.2, margin=0.0, keepout=KEEPOUT).with_dataset(
    _grid()
)
# Satisfiable only between cube corners, never against the centre.
CORNER_KEEPOUT = 1.2
RGB_CORNERS = Domain(
    "rgb", 3, 0.0, 1.0, tol=0.5, margin=0.0, keepout=CORNER_KEEPOUT
).with_dataset(_CORNERS)
# More separation than the unit cube can supply for 20 values.
RGB_INFEASIBLE = Domain(
    "rgb", 3, 0.0, 1.0, tol=0.4, margin=0.0, keepout=0.9
).with_dataset(_grid())
# The palette separation RGBZoneEnv actually asks for. Left unrestricted: the tests below attach
# the generated palette they are about.
RGB_PALETTE = Domain("rgb", 3, 0.0, 1.0, tol=0.25, margin=0.0, keepout=0.7)

# World-position separation, on a 6-wide square world.
POS_KEEPOUT = 1.2
WORLD = Domain(
    "pos", 2, -WORLD_HALF, WORLD_HALF, tol=0.4, margin=0.0, keepout=POS_KEEPOUT
)
# The same world, but keeping its draws off the walls: everything a draw produces lands in the
# middle `1 - MARGIN` of each axis, while `low`/`high` -- what a task may *name* -- are unchanged.
WORLD_MARGINED = Domain(
    "pos", 2, -WORLD_HALF, WORLD_HALF, tol=0.2, margin=MARGIN, keepout=KEEPOUT
)
DRAW_HALF = WORLD_HALF * (1.0 - MARGIN)
# Wider than the world, so no two values can ever clear it.
WORLD_INFEASIBLE = Domain(
    "pos", 2, -WORLD_HALF, WORLD_HALF, tol=0.4, margin=0.0, keepout=5.0
)
# Never draws more than one value, so it has no separation to declare.
WORLD_SOLO = Domain("pos", 2, -WORLD_HALF, WORLD_HALF, tol=0.4, margin=0.0)

# An SO(3) domain over RPY triples. Separation here is a geodesic angle, so the numbers are radians
# on a space whose diameter is pi -- a keepout of 1.0 is generous, not tight.
ROT = Domain(
    "rot",
    3,
    -math.pi,
    math.pi,
    tol=0.3,
    margin=0.0,
    keepout=1.0,
    metric=Metric.SO3_GEODESIC,
)
# Two orientations 0.002 rad apart, straddling the seam: the pair a norm on RPY calls maximally
# distant. `1e-3` is far below any keepout here and far above float32 noise.
NEAR_PI = jnp.array([0.0, 0.0, math.pi - 1e-3])
NEAR_MINUS_PI = jnp.array([0.0, 0.0, -math.pi + 1e-3])
ORIGIN = jnp.zeros(3)
# The three-value dataset the seam test draws from, in the order its indices name.
SEAM_POOL = np.stack([np.asarray(v) for v in (NEAR_PI, NEAR_MINUS_PI, ORIGIN)])
ROT_SEAM = ROT.with_dataset(SEAM_POOL)
ROT_YAWS = ROT.with_dataset(
    np.stack([np.array([0.0, 0.0, yaw]) for yaw in np.linspace(-math.pi, math.pi, 24)])
)

# Jitted entry points for the per-seed loops: an eager call rebuilds the draw's `while_loop` and
# recompiles it, a jitted one compiles once per (domain, count, pinned shape). Single-call tests
# keep the eager path.
_sample_separated = eqx.filter_jit(sample_separated)
_sample_separated_uniform = eqx.filter_jit(sample_separated_uniform)


def _min_pairwise(values: np.ndarray) -> float:
    dists = np.linalg.norm(values[:, None, :] - values[None, :, :], axis=-1)
    return float(dists[~np.eye(len(values), dtype=bool)].min())


def _pool_indices(values: jax.Array, pool: jax.Array) -> set[int]:
    """Which pool rows a draw returned. Rows come back verbatim, so the match is exact."""
    pool = np.asarray(pool)
    return {
        int(np.flatnonzero((pool == np.asarray(v)).all(axis=-1))[0]) for v in values
    }


def _min_pairwise_geodesic(values: jax.Array) -> float:
    """The geodesic twin of :func:`_min_pairwise`, built from the rotation primitives directly.

    Deliberately *not* ``ROT.distance`` -- checking a sampler's separation with the same call the
    sampler makes would pass however wrong that call is. ``geodesic_angle`` is covered on its own in
    ``test/unit_foundation/test_rotation.py``.
    """
    angles = np.asarray(_pairwise_geodesic(values))
    return float(angles[~np.eye(len(values), dtype=bool)].min())


@jax.jit
def _pairwise_geodesic(values: jax.Array) -> jax.Array:
    quats = rpy_to_quat(values)
    return geodesic_angle(quats[:, None, :], quats[None, :, :])


class TestSampleSeparated:
    @pytest.mark.parametrize("seed", range(8))
    def test_free_draws_are_mutually_separated(self, seed):
        values = _sample_separated(jax.random.key(seed), RGB, 4)
        assert values.shape == (4, 3)
        assert _min_pairwise(np.asarray(values)) >= KEEPOUT

    @pytest.mark.parametrize("seed", range(8))
    def test_fixed_values_survive_verbatim_and_are_respected(self, seed):
        """A pinned parameter is returned untouched, and the free draws are separated from it as
        well as from each other."""
        fixed = jnp.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        free = _sample_separated(jax.random.key(seed), RGB, 3, fixed)

        combined = np.concatenate([np.asarray(fixed), np.asarray(free)])
        assert _min_pairwise(combined) >= KEEPOUT
        # `fixed` is the caller's own array, unmodified -- the free draws never displace it.
        np.testing.assert_array_equal(combined[:2], np.asarray(fixed))

    def test_a_pinned_value_outside_the_dataset_is_refused(self):
        """Both doors into a restriction are checked by the same rule.

        A pinned parameter and a dataset value are the same kind of thing -- a value a task names --
        so a colour outside a four-colour palette is unsatisfiable in precisely the way
        `Domain.with_dataset` refuses at the other door. Checking only one would leave the
        restriction meaning different things depending on which side of the draw a value entered
        from, and the draw would then compose a world realising a colour the run never trained on.
        """
        off_grid = jnp.array([[0.11, 0.11, 0.11]])
        with pytest.raises(Exception, match="not in domain 'rgb''s dataset"):
            jax.block_until_ready(sample_separated(jax.random.key(0), RGB, 3, off_grid))

    def test_a_pinned_value_outside_the_domain_is_refused(self):
        """The check above's outer half, which applies with or without a dataset."""
        outside = jnp.array([[WORLD_HALF + 1.0, 0.0]])
        with pytest.raises(Exception, match="outside domain 'pos'"):
            jax.block_until_ready(
                sample_separated_uniform(jax.random.key(0), WORLD, 2, outside)
            )

    def test_zero_fixed_is_not_a_special_case(self):
        """`fixed=None` and an empty `fixed` are the same call -- the seam step 3 fills in."""
        empty = jnp.zeros((0, 3))
        a = sample_separated(jax.random.key(0), RGB, 3)
        b = sample_separated(jax.random.key(0), RGB, 3, empty)
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))

    def test_exhaustion_raises_rather_than_returning_a_violating_set(self):
        """An unsatisfiable demand raises rather than returning a set that violates the tolerance.

        Pinning parameters shrinks the feasible set, so this path is reachable in normal use, and a
        silent violation is a world that breaks its own guarantee.
        """
        with pytest.raises(Exception, match="sample_separated"):
            jax.block_until_ready(
                sample_separated(jax.random.key(0), RGB_INFEASIBLE, 20)
            )

    @pytest.mark.parametrize("seed", range(4))
    def test_exhaustion_from_over_pinning_raises(self, seed):
        """Exhaustion is judged against pins too: the free quota alone is satisfiable, but not once
        the task's pinned parameters have claimed their separation space.

        The dataset is the unit cube's corners so both halves are shuffle-independent. Two free
        draws always succeed: every corner has a face-diagonal partner 1.41 away. But pin a pair of
        *antipodal* corners and nothing is left -- every other corner is one edge (1.0) from one of
        them, which is below the 1.2 keepout."""
        feasible = _sample_separated(jax.random.key(seed), RGB_CORNERS, 2)
        assert _min_pairwise(np.asarray(feasible)) >= CORNER_KEEPOUT

        antipodes = jnp.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
        with pytest.raises(Exception, match="sample_separated"):
            jax.block_until_ready(
                _sample_separated(jax.random.key(seed), RGB_CORNERS, 1, antipodes)
            )

    def test_works_under_jit(self):
        drawn = eqx.filter_jit(lambda k: sample_separated(k, RGB, 4))
        assert np.asarray(drawn(jax.random.key(0))).shape == (4, 3)


class TestSampleSeparatedUniform:
    """The continuous twin. Same contract, different candidate source -- so these mirror the pool
    tests deliberately: a divergence between the two is the shared acceptance rule breaking."""

    @pytest.mark.parametrize("seed", range(8))
    def test_free_draws_are_separated_and_in_domain(self, seed):
        values = _sample_separated_uniform(jax.random.key(seed), WORLD, 4)

        assert values.shape == (4, 2)
        assert _min_pairwise(np.asarray(values)) >= POS_KEEPOUT
        assert (np.asarray(values) >= -WORLD_HALF).all()
        assert (np.asarray(values) <= WORLD_HALF).all()

    @pytest.mark.parametrize("seed", range(8))
    def test_fixed_values_survive_verbatim_and_are_respected(self, seed):
        fixed = jnp.array([[0.0, 0.0], [2.5, 2.5]])
        free = _sample_separated_uniform(jax.random.key(seed), WORLD, 3, fixed)

        combined = np.concatenate([np.asarray(fixed), np.asarray(free)])
        assert _min_pairwise(combined) >= POS_KEEPOUT
        np.testing.assert_array_equal(combined[:2], np.asarray(fixed))

    @pytest.mark.parametrize("seed", range(4))
    def test_the_domains_margin_keeps_a_draw_off_the_walls(self, seed):
        """A margin is a property of the *domain*, so a draw honours it without being asked.

        A per-call ``scale`` multiplier would have to be restated at every call site, and cannot
        reach the enumerated path at all -- a lattice would need its ``offset`` baked in by hand.
        """
        values = np.asarray(
            _sample_separated_uniform(jax.random.key(seed), WORLD_MARGINED, 4)
        )
        assert (np.abs(values) <= DRAW_HALF + 1e-6).all()
        # Not vacuous: the domain itself still extends past where the draw is allowed to land.
        assert WORLD_MARGINED.high[0] > WORLD_MARGINED.draw_high[0]

    def test_fixed_values_may_sit_in_the_margin_band(self):
        """The margin bounds *drawing*, not feasibility. A task may pin a value the curriculum
        would never have drawn -- a wall-adjacent target at evaluation time -- and the draw's job is
        to place the free values around it, not to object."""
        corner = jnp.array([[WORLD_HALF, WORLD_HALF]])
        free = sample_separated_uniform(jax.random.key(0), WORLD_MARGINED, 2, corner)

        combined = np.concatenate([np.asarray(corner), np.asarray(free)])
        assert _min_pairwise(combined) >= KEEPOUT
        np.testing.assert_array_equal(combined[:1], np.asarray(corner))
        # The pinned value keeps its place in the margin band; the free ones still respect it.
        assert (np.abs(np.asarray(free)) <= DRAW_HALF + 1e-6).all()

    def test_exhaustion_raises_rather_than_returning_a_violating_set(self):
        with pytest.raises(Exception, match="sample_separated_uniform"):
            jax.block_until_ready(
                sample_separated_uniform(
                    jax.random.key(0), WORLD_INFEASIBLE, 8, max_iters=2000
                )
            )

    def test_works_under_jit(self):
        drawn = eqx.filter_jit(lambda k: sample_separated_uniform(k, WORLD, 4))
        assert np.asarray(drawn(jax.random.key(0))).shape == (4, 2)


class TestKeepoutIsOnlyRequiredWhenSeparationIsMeaningful:
    """A single value has nothing to be separated from, so a domain that never draws more than one
    need not declare a keepout at all. This is the deferred half of `Domain`'s optional keepout: it
    is not "no separation", it is "no separation *demanded of this call*", and the demand is made
    where the count is known rather than where the domain is written."""

    def test_a_single_draw_needs_no_keepout(self):
        assert sample_separated_uniform(jax.random.key(0), WORLD_SOLO, 1).shape == (
            1,
            2,
        )

    def test_a_single_draw_against_no_fixed_values_needs_no_keepout(self):
        """`num_free=0` with one pinned value is the same situation reached from the other side."""
        pinned = jnp.array([[1.0, 1.0]])
        assert sample_separated_uniform(
            jax.random.key(0), WORLD_SOLO, 0, pinned
        ).shape == (0, 2)

    def test_two_draws_without_a_keepout_raise(self):
        """The failure this ordering buys: it names the domain and the count, at the call that
        actually needs a separation, instead of defaulting to zero and silently drawing two values
        on top of each other."""
        with pytest.raises(ValueError, match="keepout"):
            sample_separated_uniform(jax.random.key(0), WORLD_SOLO, 2)

    def test_one_free_draw_against_one_pinned_value_still_needs_a_keepout(self):
        """Two values is two values however they arrive -- the count is free plus pinned."""
        pinned = jnp.array([[1.0, 1.0]])
        with pytest.raises(ValueError, match="keepout"):
            sample_separated_uniform(jax.random.key(0), WORLD_SOLO, 1, pinned)


class TestApplyDomainOffset:
    @pytest.mark.parametrize("seed", range(8))
    def test_displacement_is_bounded_and_stays_in_domain(self, seed):
        """The guarantee callers depend on: an object lands within `delta` of the parameter it
        realises, so it satisfies any proposition tolerance at least that wide. Clipping to the
        domain is a contraction, so it cannot push the displacement back over `delta`."""
        values = jnp.array([[1.0, 0.0, 0.0], [0.5, 0.5, 0.5], [0.0, 0.0, 1.0]])
        offset = apply_domain_offset(jax.random.key(seed), values, RGB, OFFSET)

        displacement = np.linalg.norm(np.asarray(offset - values), axis=-1)
        assert (displacement <= OFFSET + 1e-6).all()
        assert (np.asarray(offset) >= np.array(RGB.low) - 1e-6).all()
        assert (np.asarray(offset) <= np.array(RGB.high) + 1e-6).all()

    def test_zero_delta_is_the_identity(self):
        values = jnp.array([[1.0, 0.0, 0.0]])
        assert apply_domain_offset(jax.random.key(0), values, RGB, 0.0) is values

    def test_respects_a_non_unit_domain(self):
        """One mechanism parameterised by `Domain` -- not an rgb-specific [0, 1] clip."""
        values = jnp.array([[3.0, -3.0], [0.0, 0.0]])
        offset = apply_domain_offset(jax.random.key(0), values, WORLD, 1.0)
        assert (np.asarray(offset) >= -WORLD_HALF - 1e-6).all()
        assert (np.asarray(offset) <= WORLD_HALF + 1e-6).all()


class TestFarthestPointsIsADrawableDataset:
    """The seam between the two modules: a generated dataset must be a usable *input* to a draw.

    `FarthestPoints` is covered on its own in ``test/environments/test_datasets.py`` -- its
    determinism, its two pipeline positions, its refusals. What belongs here is the only thing
    that couples it to this module, and it is the property the RGBZoneEnv "how many distinct
    colours" configs actually depend on: separation degrades as a palette grows against a fixed
    domain, so this is the check that says how large a palette the environment can ask for before
    the draw over it starts failing.
    """

    @pytest.mark.parametrize("num_points", [4, 7, 10, 125])
    def test_a_generated_palette_supports_a_separated_draw(self, num_points):
        palette = RGB_PALETTE.with_dataset(
            FarthestPoints(num_samples=num_points)(RGB_PALETTE, None)
        )

        assert len(palette.dataset) == num_points
        key = jax.random.key(1)
        for _ in range(16):
            key, subkey = jax.random.split(key)
            drawn = _sample_separated(subkey, palette, 4)
            dists = np.linalg.norm(
                np.asarray(drawn)[:, None] - np.asarray(drawn)[None], axis=-1
            )
            assert dists[np.triu_indices(4, 1)].min() >= RGB_PALETTE.keepout - 1e-5


class TestGeodesicMetric:
    """The separation test uses the *domain's* distance, not a norm chosen by the sampler.

    On an SO(3) domain a Euclidean norm is wrong in the direction that matters: the seam (yaw `+pi`
    vs `-pi`) reads as the largest distance the space admits while being the same orientation, so a
    sampler trusting it declares two coincident targets separated.
    """

    def test_the_seam_pair_is_rejected_where_a_norm_would_accept_it(self):
        """The differentiating case, built so a Euclidean reading gives the opposite answer.

        `NEAR_PI` and `NEAR_MINUS_PI` are 0.002 rad apart geodesically and ~2*pi apart as RPY
        triples. With a keepout of 1.0 rad only one of them can be drawn alongside `ORIGIN`; a
        Euclidean sampler would return the pair and call it separated.
        """
        near_pi, near_minus_pi, origin = 0, 1, 2
        for seed in range(16):
            values = _sample_separated(jax.random.key(seed), ROT_SEAM, 2)
            drawn = _pool_indices(values, SEAM_POOL)
            # Only two pairs are feasible, and both contain the origin.
            assert drawn in ({near_pi, origin}, {near_minus_pi, origin}), (
                f"seed {seed} drew {drawn}, which is the seam pair a norm would accept"
            )

    def test_dataset_draws_are_separated_in_the_domains_own_metric(self):
        for seed in range(8):
            values = _sample_separated(jax.random.key(seed), ROT_YAWS, 3)
            assert _min_pairwise_geodesic(values) >= ROT.keepout

    def test_uniform_draws_are_separated_in_the_domains_own_metric(self):
        for seed in range(8):
            values = _sample_separated_uniform(jax.random.key(seed), ROT, 3)
            assert values.shape == (3, 3)
            assert _min_pairwise_geodesic(values) >= ROT.keepout
