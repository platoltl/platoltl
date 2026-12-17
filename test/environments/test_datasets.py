"""Tests for finite datasets: the generators that build one, and the door they come through.

Three separate concerns kept in one file, because what they have to guarantee is that they
*compose*:

* `platoltl.environments.datasets` -- how a dataset is built, as a pipeline of generators. A
  generator both subsets a grid and separates what it keeps; a stage that does only one of those
  cannot be composed with the other.
* `Domain.with_dataset` -- what a *valid* dataset is. Every check lives here rather than in the
  generator, so a generator written next year inherits them.
* `Alphabet.with_datasets` -- keyed by domain name, so one config cannot cover two domains that
  merely share a spelling.
"""

import math

import jax
import numpy as np
import pytest

from platoltl.environments.datasets import FarthestPoints, Grid
from platoltl.environments.predicates import Alphabet, Domain, Metric, PredicateSpec
from test.conftest import make_shipped_env

# The three shapes of domain the shipped environments actually have: a unit cube (colours), a
# signed world (positions), and a lattice of cells.
RGB = Domain("rgb", 3, 0.0, 1.0, tol=0.25, margin=0.0, keepout=0.7)
WORLD = Domain("pos", 2, -1.0, 1.0, tol=0.2, margin=0.0, keepout=0.5)
CELLS = Domain("coord", 2, 0.0, 20.0, tol=0.0, margin=0.0, keepout=5.0, integral=True)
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
# The same two, with a quarter of each axis kept clear of the walls. `WORLD_MARGINED` draws from
# [-0.75, 0.75]; `CELLS_MARGINED` asks for [2.5, 17.5] and, being integral, realises [3, 17].
WORLD_MARGINED = Domain("pos", 2, -1.0, 1.0, tol=0.2, margin=0.25, keepout=0.5)
CELLS_MARGINED = Domain(
    "coord", 2, 0.0, 20.0, tol=0.0, margin=0.25, keepout=5.0, integral=True
)


def _rows(values) -> set[tuple[float, ...]]:
    return {tuple(row) for row in np.asarray(values).tolist()}


class TestGridDefaults:
    """Everything a grid can derive from its domain, it derives.

    A config that omits ``offset`` and ``interval`` gets the same grid as one that spells them out
    from the domain it is over. These pin that equality, so a config can drop the restatement.
    """

    @pytest.mark.parametrize(
        ("domain", "n", "offset", "interval"),
        [
            (RGB, 11, 0.0, 0.1),  # every rgb grid in the tree
            (RGB, 5, 0.0, 0.25),
            (WORLD, 11, -1.0, 0.2),  # every xyz / xyxy / xyzxyz grid
        ],
    )
    def test_the_stated_form_and_the_derived_form_are_one_grid(
        self, domain, n, offset, interval
    ):
        derived = Grid(n=n)(domain, None)
        stated = Grid(n=n, offset=offset, interval=interval)(domain, None)
        np.testing.assert_allclose(np.asarray(derived), np.asarray(stated), atol=1e-6)

    def test_an_integral_domain_defaults_to_every_one_of_its_cells(self):
        """``n`` too, for an integral domain: "the whole world" needs no numbers written down.

        This is what lets FalloutWorld's location dataset follow ``grid_size`` with nothing in the
        config saying so. A stated ``n`` could name a grid the environment was never built at, and
        did -- the deleted ``*_small`` configs were an ``n: 9`` inside a 21x21 world.
        """
        cells = Grid()(CELLS, None)
        assert cells.shape == (21 * 21, 2)
        assert _rows(cells) == {
            (float(x), float(y)) for x in range(21) for y in range(21)
        }

    def test_a_continuous_domain_refuses_to_guess_how_many(self):
        with pytest.raises(ValueError, match="`n` is required"):
            Grid()(RGB, None)

    def test_a_stated_grid_may_be_a_sub_lattice_rather_than_the_whole_domain(self):
        """The opt-in the default protects: a coarse vocabulary, for the sparsity ablation."""
        pool = Grid(n=5, offset=2.0, interval=4.0)(CELLS, None)
        assert pool.shape == (25, 2)
        assert sorted({row[0] for row in _rows(pool)}) == [2.0, 6.0, 10.0, 14.0, 18.0]

    def test_per_axis_n_must_match_the_domains_dimension(self):
        with pytest.raises(ValueError, match="3-dimensional"):
            Grid(n=[4, 4])(RGB, None)


class TestGridParity:
    """The seen/unseen split, as one tri-state rather than a ``checkerboard``/``invert`` pair."""

    def test_the_halves_are_disjoint_and_together_are_the_whole_lattice(self):
        whole = _rows(Grid()(CELLS, None))
        seen = _rows(Grid(parity=0)(CELLS, None))
        unseen = _rows(Grid(parity=1)(CELLS, None))
        assert not (seen & unseen)
        assert seen | unseen == whole

    def test_a_parity_that_is_not_a_parity_is_refused(self):
        with pytest.raises(ValueError, match="parity"):
            Grid(parity=2)


class TestTheMarginBoundsWhatIsDerivedNotWhatIsStated:
    """The one deliberate asymmetry in this module.

    A ``margin`` says where values *should* go; ``low``/``high`` say where they *may* go. So a
    generator that derives its numbers from the domain gets the margin for free, and one that
    states them has said something more specific and is checked only against the domain. This is
    what lets the warehouse's ``11s.yaml`` collapse to ``Grid(n: 11)``: its ``offset: -2.5`` was a
    wall margin hand-baked into a lattice, at 0.833, because the multiplier expressing the same
    margin elsewhere was 0.8 and could not reach the enumerated path at all.
    """

    def test_a_derived_grid_spans_the_draw_region(self):
        derived = Grid(n=11)(WORLD_MARGINED, None)
        stated = Grid(n=11, offset=-0.75, interval=0.15)(WORLD, None)
        np.testing.assert_allclose(np.asarray(derived), np.asarray(stated), atol=1e-6)
        assert np.abs(np.asarray(derived)).max() == pytest.approx(0.75)

    def test_an_integral_default_grid_is_every_cell_of_the_draw_region(self):
        """And of the *realised* region: [2.5, 17.5] holds no cell at either end, so 3..17."""
        cells = Grid()(CELLS_MARGINED, None)
        assert cells.shape == (15 * 15, 2)
        assert _rows(cells) == {
            (float(x), float(y)) for x in range(3, 18) for y in range(3, 18)
        }

    def test_a_stated_grid_may_reach_past_the_margin(self):
        """Into the band, but not past the domain -- `Domain.with_dataset` still owns that."""
        full = Grid(n=11, offset=-1.0, interval=0.2)(WORLD_MARGINED, None)
        assert np.abs(np.asarray(full)).max() == pytest.approx(1.0)
        WORLD_MARGINED.with_dataset(np.asarray(full))
        with pytest.raises(ValueError, match="outside"):
            WORLD_MARGINED.with_dataset(
                np.asarray(Grid(n=11, offset=-1.5, interval=0.3)(WORLD_MARGINED, None))
            )

    def test_farthest_points_respects_the_margin_when_it_is_a_source(self):
        """It draws, so it draws from the draw region."""
        values = np.asarray(FarthestPoints(num_samples=8)(WORLD_MARGINED, None))
        assert (np.abs(values) <= 0.75 + 1e-6).all()

    def test_farthest_points_ignores_the_margin_when_it_is_a_filter(self):
        """It is subsampling a set that has already decided where its values live -- a grid that
        reaches into the band is not something a later filter should quietly crop."""
        full = Grid(n=11, offset=-1.0, interval=0.2)(WORLD_MARGINED, None)
        subset = FarthestPoints(num_samples=4)(WORLD_MARGINED, full)
        assert _rows(subset) <= _rows(full)
        assert np.abs(np.asarray(subset)).max() > WORLD_MARGINED.draw_high[0]


class TestPipelines:
    """A dataset is an ordered list of generators: the first sources, the rest filter."""

    def test_farthest_points_sources_from_the_domain(self):
        palette = FarthestPoints(num_samples=4)(RGB, None)
        assert palette.shape == (4, 3)
        assert (np.asarray(palette) >= np.asarray(RGB.low) - 1e-6).all()
        assert (np.asarray(palette) <= np.asarray(RGB.high) + 1e-6).all()

    def test_farthest_points_filters_what_it_is_handed(self):
        """A filter runs over the stage before it, so its output is a subset of that stage's.

        Both halves matter downstream: the subset has to be grid cells, and it has to be spread,
        because the spread decides whether a draw over it can place two locations a keepout apart.
        """
        cells = Grid()(CELLS, None)
        subset = FarthestPoints(num_samples=128)(CELLS, cells)
        assert subset.shape == (128, 2)
        assert _rows(subset) <= _rows(cells)
        assert len(_rows(subset)) == 128

    def test_a_filter_keeps_the_values_farthest_apart(self):
        """The subset is the farthest-apart one, which is the property the draw downstream needs."""
        cells = Grid()(CELLS, None)
        chosen = np.asarray(FarthestPoints(num_samples=8)(CELLS, cells))
        dists = np.linalg.norm(chosen[:, None, :] - chosen[None, :, :], axis=-1)
        nearest = dists[~np.eye(len(chosen), dtype=bool)].min()
        # 8 well-spread cells of a 21x21 grid sit whole world-quadrants apart; a `choice`-style
        # subsample of 8 lands neighbours next to each other routinely.
        assert nearest >= CELLS.keepout

    def test_the_dataset_is_the_seed_not_the_run(self):
        """Fixed in the config, so "the colours the policy has seen" means something across seeds."""
        a = FarthestPoints(num_samples=6, seed=0)(RGB, None)
        b = FarthestPoints(num_samples=6, seed=0)(RGB, None)
        c = FarthestPoints(num_samples=6, seed=1)(RGB, None)
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
        assert not np.allclose(np.asarray(a), np.asarray(c))

    def test_the_metric_is_the_domains_own(self):
        """A palette over SO(3) is spread by geodesic angle; a norm on RPY is wrong at the seam."""
        rots = FarthestPoints(num_samples=4, seed=0)(ROT, None)
        assert rots.shape == (4, 3)
        dists = np.asarray(ROT.distance(rots[:, None, :], rots[None, :, :]))
        assert dists[~np.eye(4, dtype=bool)].min() > 0.0

    def test_a_grid_after_a_generator_is_refused(self):
        """A source in filter position would silently discard everything before it."""
        with pytest.raises(ValueError, match="must come first"):
            Grid(n=5)(RGB, FarthestPoints(num_samples=4)(RGB, None))

    def test_asking_a_filter_for_more_than_it_was_handed_is_refused(self):
        cells = Grid(n=3)(CELLS, None)
        with pytest.raises(ValueError, match="handed only"):
            FarthestPoints(num_samples=100)(CELLS, cells)

    def test_a_source_needs_enough_candidates(self):
        with pytest.raises(ValueError, match="num_candidates"):
            FarthestPoints(num_samples=32, num_candidates=16)(RGB, None)


class TestWithDataset:
    """The single door, so the checks below cover every generator that will ever exist."""

    def test_containment_not_equality(self):
        """A dataset restricts the domain; it is never required to exhaust it."""
        restricted = RGB.with_dataset(np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]))
        assert restricted.dataset == ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
        assert restricted.dataset_array.shape == (2, 3)
        # The original is untouched: a domain is the environment's, a dataset is a sampler's.
        assert RGB.dataset is None

    def test_a_value_outside_the_domain_raises_rather_than_clipping(self):
        """An out-of-domain value raises instead of being clipped.

        An off-world coordinate is a task no episode can satisfy. Clipping it substitutes a
        *different* task that quietly succeeds, so the disagreement has to surface here.
        """
        with pytest.raises(ValueError, match="outside the domain"):
            CELLS.with_dataset(np.array([[0.0, 0.0], [21.0, 0.0]]))

    def test_float_error_at_a_bound_is_snapped_rather_than_refused(self):
        """``offset + k * interval`` can overshoot by ~1e-7, which is a disagreement about nothing."""
        restricted = RGB.with_dataset(np.array([[1.0 + 1e-9, 0.0, 0.0]]))
        assert restricted.dataset == ((1.0, 0.0, 0.0),)

    def test_an_off_lattice_value_in_an_integral_domain_raises(self):
        with pytest.raises(ValueError, match="non-lattice"):
            CELLS.with_dataset(np.array([[0.5, 3.0]]))

    def test_duplicates_raise(self):
        with pytest.raises(ValueError, match="repeats"):
            RGB.with_dataset(np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]))

    def test_an_empty_dataset_raises(self):
        with pytest.raises(ValueError, match="empty"):
            RGB.with_dataset(np.zeros((0, 3)))

    def test_the_wrong_width_raises(self):
        with pytest.raises(ValueError, match=r"\(N, 3\)"):
            RGB.with_dataset(np.zeros((4, 2)))


class TestWithDatasets:
    """Keyed by domain, and exhaustive -- both load-bearing."""

    def test_null_is_written_rather_than_omitted(self):
        """ "Continuous" is a real configuration, so it must be *said*.

        An omitted domain would mean the same thing silently: PosesEnv would draw orientations
        from the whole of SO(3) because a config listed ``pos`` and forgot ``rot``.
        """
        env, _ = make_shipped_env("FalloutWorld")
        with pytest.raises(ValueError, match="missing \\['coord'\\]"):
            env.alphabet.with_datasets({"thr": None})
        assert env.alphabet.with_datasets({"thr": None, "coord": None}) == env.alphabet

    def test_an_unknown_domain_is_an_error_not_an_ignored_key(self):
        """How a stale config survives a renamed domain -- silently, until this."""
        env, _ = make_shipped_env("FalloutWorld")
        with pytest.raises(ValueError, match="unknown \\['grid'\\]"):
            env.alphabet.with_datasets({"thr": None, "coord": None, "grid": None})

    def test_an_empty_pipeline_is_not_a_way_to_write_null(self):
        env, _ = make_shipped_env("FalloutWorld")
        with pytest.raises(ValueError, match="empty generator pipeline"):
            env.alphabet.with_datasets({"thr": None, "coord": []})

    def test_one_domain_shared_by_two_predicates_is_configured_once(self):
        """RGBXYWarehouseEnv's ``rgb`` is an argument of both ``has`` and ``xy``.

        Keyed by predicate it would have to be described twice, free to disagree; keyed by domain
        there is one place to write it and one dataset to be restricted.
        """
        env, _ = make_shipped_env("RGBXYWarehouseEnv")
        assert sorted(env.alphabet.domains) == ["pos", "rgb"]
        restricted = env.alphabet.with_datasets(
            {"rgb": [FarthestPoints(num_samples=4)], "pos": None}
        )
        datasets = {
            domain.name: domain.dataset
            for pred in restricted.predicates
            for domain in pred.args
        }
        assert len(datasets["rgb"]) == 4
        assert datasets["pos"] is None

    def test_the_environments_own_alphabet_is_untouched(self):
        """Training and evaluation attach *different* datasets to the same environment."""
        env, _ = make_shipped_env("RGBZoneEnv")
        train = env.alphabet.with_datasets({"rgb": [FarthestPoints(num_samples=4)]})
        assert train is not env.alphabet
        assert env.alphabet.domains["rgb"].dataset is None
        assert len(train.domains["rgb"].dataset) == 4

    def test_a_restricted_alphabet_is_still_hashable(self):
        """`Alphabet` is a static `eqx.filter_jit` argument, so a dataset must not be an array."""
        env, _ = make_shipped_env("RGBZoneEnv")
        restricted = env.alphabet.with_datasets({"rgb": [Grid(n=5)]})
        assert hash(restricted.domains["rgb"]) == hash(restricted.domains["rgb"])
        assert restricted.domains["rgb"] != env.alphabet.domains["rgb"]


def test_a_generator_is_any_callable():
    """The extension point, exercised rather than asserted in prose.

    Nothing in this layer knows what a `Grid` is; a forward-kinematics envelope or a table of arm
    configurations is a config line naming a different ``_target_``, not a change to either module.
    """

    def two_reds(_domain, values):
        assert values is None
        return np.array([[1.0, 0.0, 0.0], [0.5, 0.0, 0.0]])

    alphabet = Alphabet(
        (PredicateSpec("zone", (RGB,), cap=2, supply=2),), {"zone": 2}
    ).with_datasets({"rgb": [two_reds]})
    assert alphabet.domains["rgb"].dataset == ((1.0, 0.0, 0.0), (0.5, 0.0, 0.0))


def test_the_pipeline_runs_at_build_time_not_under_jit():
    """A generator is called once, when the sampler is built -- so it may raise, loop, and use numpy.

    Pinned because it is what lets validation be Python rather than a `jax` check that cannot see
    its own values, and what makes a dataset the run's identity rather than a per-episode draw.
    """
    calls = []

    def counting(domain, values):
        calls.append(domain.name)
        return Grid(n=4)(domain, values)

    env, _ = make_shipped_env("RGBZoneEnv")
    alphabet = env.alphabet.with_datasets({"rgb": [counting]})
    assert calls == ["rgb"]
    jax.block_until_ready(alphabet.domains["rgb"].dataset_array)
    assert calls == ["rgb"]
