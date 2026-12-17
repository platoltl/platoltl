"""FalloutWorld's datasets: the shipped configs, and what integrality guarantees.

The generic `platoltl.environments.datasets` pipeline is covered in
``test/environments/test_datasets.py``. What lives here is what is fallout-specific:

* the shipped ``datasets:`` blocks resolve against the shipped environment, at the grid size it is
  actually built at;
* ``coord`` is an integral domain, so a location draw lands on a cell and the separation the
  draw enforces is the separation the world gets. Everything downstream (the radiation kernels,
  the erosion radius) is budgeted against that equality.
"""

import jax
import numpy as np
import pytest
from hydra.utils import instantiate
from omegaconf import OmegaConf

from platoltl.environments.datasets import Grid
from test.conftest import REPO_ROOT, make_shipped_env

_ENV, _PARAMS = make_shipped_env("FalloutWorld")
_CONFIG_DIR = REPO_ROOT / "conf" / "envs" / "fallout_world"


def _shipped_datasets(group: str, name: str):
    """The ``datasets:`` block of a shipped config, instantiated the way a run instantiates it.

    Read from the config rather than restated here: a test that transcribes the generators stops
    testing the shipped configuration the moment someone edits one.
    """
    cfg = OmegaConf.load(_CONFIG_DIR / group / f"{name}.yaml")
    return instantiate(cfg[group].datasets)


def _shipped_names(group: str) -> list[str]:
    return sorted(p.stem for p in (_CONFIG_DIR / group).glob("*.yaml"))


def _dataset_of(alphabet, domain: str) -> np.ndarray | None:
    values = alphabet.domains[domain].dataset
    return None if values is None else np.asarray(values)


@pytest.mark.parametrize("group", ["curriculum", "eval_sampler"])
def test_every_shipped_config_resolves_against_the_shipped_world(group):
    """The end the configs are for. Each block names the domains and each generator produces
    values the domain accepts -- an off-lattice or off-world one raises in `Domain.with_dataset`.
    """
    names = _shipped_names(group)
    assert names, f"no {group} configs found"
    for name in names:
        restricted = _ENV.alphabet.with_datasets(_shipped_datasets(group, name))
        for domain in ("thr", "coord"):
            values = _dataset_of(restricted, domain)
            assert values is None or len(values) > 0, f"{group}/{name}: {domain}"


@pytest.mark.parametrize("grid_size", [9, 21])
def test_the_cells_follow_grid_size_with_nothing_in_the_config_saying_so(grid_size):
    """The cell count follows the environment's own domain, with no ``n`` in the config.

    An ``n`` in the config can name a grid the environment was never built at, which draws
    locations from a 9x9 grid inside a 21x21 world.
    """
    env, _ = make_shipped_env("FalloutWorld", grid_size=grid_size)
    seen = env.alphabet.with_datasets(_shipped_datasets("curriculum", "checkerboard"))
    unseen = env.alphabet.with_datasets(
        _shipped_datasets("eval_sampler", "checkerboard_unseen")
    )
    halves = [_dataset_of(a, "coord") for a in (seen, unseen)]
    assert sum(len(h) for h in halves) == grid_size**2
    seen_cells, unseen_cells = ({tuple(r) for r in h.tolist()} for h in halves)
    assert not (seen_cells & unseen_cells)
    assert max(max(c) for c in seen_cells | unseen_cells) == grid_size - 1


def test_the_evaluation_thresholds_are_interleaved_between_the_trained_ones():
    """The other half of the seen/unseen split, and the reason ``thr``'s eval grid states its
    numbers: 6 values at 0.25 + 0.1k sit strictly between the 7 at 0.2 + 0.1k. A grid that merely
    restated the domain would evaluate on exactly what training saw.
    """
    trained = _dataset_of(
        _ENV.alphabet.with_datasets(_shipped_datasets("curriculum", "checkerboard")),
        "thr",
    )[:, 0]
    held_out = _dataset_of(
        _ENV.alphabet.with_datasets(
            _shipped_datasets("eval_sampler", "checkerboard_unseen")
        ),
        "thr",
    )[:, 0]
    assert not (set(np.round(trained, 6)) & set(np.round(held_out, 6)))
    midpoints = (np.sort(trained)[:-1] + np.sort(trained)[1:]) / 2
    np.testing.assert_allclose(np.sort(held_out), midpoints, atol=1e-6)


def test_the_trained_threshold_grid_is_the_declared_band():
    """The shipped ``n: 7`` spans exactly ``[threshold_min, threshold_max]``.

    Which is why ``offset`` and ``interval`` are absent from it: they were the band written a
    second time, in a file with no way to notice the band moving.
    """
    thr = _dataset_of(
        _ENV.alphabet.with_datasets(_shipped_datasets("curriculum", "checkerboard")),
        "thr",
    )
    assert thr.shape == (7, 1)
    assert float(thr.min()) == pytest.approx(_PARAMS.threshold_min)
    assert float(thr.max()) == pytest.approx(_PARAMS.threshold_max)


def test_a_grid_that_is_not_cells_of_this_world_is_refused():
    """The failure the default protects against, made loud for a config that opts out of it.

    An off-lattice or off-world coordinate is a `loc` no episode can ever satisfy, so the task is
    silently impossible rather than merely odd -- exactly what the deleted ``n: 9`` configs did.
    """
    for grid in (
        Grid(n=21, offset=1.0, interval=1.0),  # runs off the far edge
        Grid(n=5, offset=0.5, interval=4.0),  # lands between cells
    ):
        with pytest.raises(ValueError, match="outside the domain|non-lattice"):
            _ENV.alphabet.with_datasets({"thr": None, "coord": [grid]})


# The tightest integer pair at Manhattan 7 is (4, 3), so the shipped keepout implies this.
_EUCLIDEAN_FLOOR = 5.0


class TestIntegralCoordinates:
    """The separation the draw enforces is the separation the world gets.

    A draw that needed rounding would lose up to ``sqrt(2)`` of separation *after* the keepout had
    been enforced, and every footprint `radiation.py` carves is budgeted against the declared
    number rather than a realised one.
    """

    @pytest.mark.parametrize("seed", range(8))
    def test_a_reset_places_locations_at_the_declared_keepout(self, seed):
        state, _ = jax.block_until_ready(
            _ENV.reset(jax.random.key(seed), None, _PARAMS)
        )
        cells = np.asarray(_ENV._cells(state.pred_inst_params)).astype(float)
        domain = _ENV.alphabet.domains["coord"]

        assert cells.shape == (_ENV.alphabet.count("loc"), 2)
        off_diag = ~np.eye(len(cells), dtype=bool)
        dists = np.asarray(domain.distance(cells[:, None, :], cells[None, :, :]))
        nearest = dists[off_diag].min()
        assert nearest >= domain.keepout, (
            f"seed {seed}: locations {nearest:.3f} apart under {domain.metric}, below the declared "
            f"keepout {domain.keepout}."
        )

        # `radiation.py` budgets its carved footprints against the Euclidean clearance the Manhattan
        # keepout implies, so that floor is the one the field generator actually needs.
        euclid = np.linalg.norm(cells[:, None, :] - cells[None, :, :], axis=-1)
        nearest_euclid = euclid[off_diag].min()
        assert nearest_euclid >= _EUCLIDEAN_FLOOR, (
            f"seed {seed}: locations {nearest_euclid:.3f} apart in Euclidean terms, below the "
            f"{_EUCLIDEAN_FLOOR} floor `radiation.py` budgets against."
        )

    @pytest.mark.parametrize("seed", range(8))
    def test_the_drawn_parameters_are_already_cells(self, seed):
        """Drawn parameters equal their cast to `_cells`, so that cast is a dtype change only.

        A parameter that needed rounding is one the model reads and the labeller compares against
        different values, which loses the separation the draw enforced.
        """
        state, _ = jax.block_until_ready(
            _ENV.reset(jax.random.key(seed), None, _PARAMS)
        )
        coords = np.asarray(state.pred_inst_params.loc.coord_0)
        np.testing.assert_array_equal(coords, np.round(coords))
        assert coords.dtype == np.float32, (
            "the parameters are one pytree the model reads; an integer leaf would make it "
            "mixed-dtype for the sake of a field whose values happen to be whole numbers"
        )
