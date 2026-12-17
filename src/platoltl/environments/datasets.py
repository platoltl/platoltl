"""Generators for the finite datasets a `Domain` can be restricted to.

A dataset is the set of values a task may name in one domain -- a colour palette, the cells of a
grid world, a held-out half of them. `Domain.with_dataset` owns what a valid dataset is; this module
owns how one is built. A generator is any callable ``(domain, values) -> values``, so a new one (a
forward-kinematics reachable set, a table of arm configurations) is a config line rather than a
change to either module.

A pipeline, not a flag. A config gives an ordered list of generators: the first receives ``None``
and produces a set of values, each later one filters what it is handed. :class:`FarthestPoints` in
either position is a source or a subsampler accordingly.

A generator derives from the domain whatever the config does not state: ``offset`` defaults to the
lower bound and ``interval`` to the spacing that makes ``n`` points span the region. A config that
states them is saying something the domain does not -- an evaluation grid interleaved between the
training one.

The region a generator derives from is the domain's draw region (`Domain.draw_low`/``draw_high``):
the range inset by its ``margin``.

A generator that states ``offset``/``interval`` may reach past the margin, and is checked only
against ``low``/``high``. The margin is a default, not a bound; the bound is feasibility, and
`Domain.with_dataset` owns it. Derived values respect the margin, stated values override it, and a
stated value outside the domain still raises. :class:`FarthestPoints` likewise respects the margin
when it is a source (it draws) and ignores it when it is a filter (the set it was handed already
decided).
"""

from collections.abc import Sequence

import jax
import jax.numpy as jnp

from platoltl.environments.param_sampling import uniform_in
from platoltl.environments.predicates import Domain, as_per_axis
from platoltl.utils.grid_utils import generate_checkerboard_grid, generate_grid

# One value has nothing to be farthest from, and no interval to space itself by.
_MIN_LATTICE_POINTS = 2


class Grid:
    """A regular lattice over a domain, optionally halved by index parity.

    A plain class, not a dataclass -- and neither is any other generator here. Under Hydra's default
    ``_convert_="none"``, a ``_target_`` naming a dataclass is silently turned back into a plain
    ``DictConfig`` with the ``_target_`` key stripped: no error, no object, just a mapping where the
    caller expected a callable. A plain class is always instantiated. This rules out `eqx.Module`,
    which is a dataclass; a generator runs once at sampler build and holds no arrays.

    Args:
        n: points per axis, an int or one per axis. Defaults to every lattice point of an integral
            domain's draw region; required for any other domain, where there is no such thing as
            "all of them".
        offset: the lattice's first point. Defaults to the draw region's lower bound.
        interval: the spacing. Defaults to the value that makes ``n`` points span the draw region
            exactly, which is what every grid config in the tree was spelling out by hand. Stating
            it (or ``offset``) opts out of the margin, not out of the domain: the lattice may extend
            into the margin band but not past ``low``/``high``.
        parity: ``None`` for the whole lattice, or ``0``/``1`` to keep only the points whose index
            sum has that parity -- two disjoint halves that together cover it. This is how an
            environment holds locations back from training to evaluate on. It is a property of a
            *lattice* (bare points carry no index to test), which is why it is a field here rather
            than a generator of its own, and one tri-state rather than the ``checkerboard``/
            ``invert`` flag pair it replaces.
    """

    def __init__(
        self,
        n: int | Sequence[int] | None = None,
        offset: float | Sequence[float] | None = None,
        interval: float | Sequence[float] | None = None,
        parity: int | None = None,
    ):
        if parity not in (None, 0, 1):
            raise ValueError(f"Grid: parity must be None, 0 or 1, got {parity!r}.")
        self.n = n
        self.offset = offset
        self.interval = interval
        self.parity = parity

    def __call__(self, domain: Domain, values: jax.Array | None) -> jax.Array:
        if values is not None:
            raise ValueError(
                f"Grid: nothing to build a lattice from -- it is a source, so it must come first "
                f"in domain {domain.name!r}'s pipeline, not after a generator that has already "
                "produced values."
            )
        n, offset, interval = self._resolve(domain)
        if self.parity is None:
            return generate_grid(
                dim=domain.dim, n=n, offset=offset, interval=interval
            ).reshape(-1, domain.dim)
        return generate_checkerboard_grid(
            dim=domain.dim,
            n=n,
            offset=offset,
            interval=interval,
            invert=bool(self.parity),
        )

    def _resolve(
        self, domain: Domain
    ) -> tuple[tuple[int, ...], tuple[float, ...], tuple[float, ...]]:
        """``(n, offset, interval)`` per axis, taking from the domain whatever was not stated."""
        dim = domain.dim
        # All three defaults come from the draw region, not the full range: deriving `n` from one
        # box and `offset` from another would produce a lattice that fits neither.
        lows, highs = domain.draw_low, domain.draw_high
        if self.n is None:
            if not domain.integral:
                raise ValueError(
                    f"Grid over domain {domain.name!r}: `n` is required. Only an integral domain "
                    "has a lattice of its own to default to; over a continuous one there is no "
                    "such thing as 'every point', so how many is a choice the config must make."
                )
            n = tuple(round(hi - lo) + 1 for lo, hi in zip(lows, highs, strict=True))
        elif isinstance(self.n, int):
            n = (self.n,) * dim
        else:
            n = tuple(int(v) for v in self.n)
            if len(n) != dim:
                raise ValueError(
                    f"Grid over domain {domain.name!r}: `n` has {len(n)} entries but the domain "
                    f"is {dim}-dimensional."
                )
        if any(k < 1 for k in n):
            raise ValueError(
                f"Grid over domain {domain.name!r}: every axis needs at least one point, got {n}."
            )

        offset = (
            lows
            if self.offset is None
            else as_per_axis(self.offset, dim, f"Grid over {domain.name!r}: offset")
        )
        if self.interval is None:
            # The spacing that makes `n` points span the draw region. For the integral default this
            # is exactly 1.0, so "every cell of the world" needs no numbers written down at all.
            interval = tuple(
                0.0 if k < _MIN_LATTICE_POINTS else (hi - lo) / (k - 1)
                for k, lo, hi in zip(n, lows, highs, strict=True)
            )
        else:
            interval = as_per_axis(
                self.interval, dim, f"Grid over {domain.name!r}: interval"
            )
        return n, offset, interval


class FarthestPoints:
    """``num_samples`` maximally-separated values: a source over the domain, or a filter on a set.

    Farthest point sampling -- keep one value at random, then repeatedly take whichever candidate
    is farthest from everything kept so far. Its two positions in a pipeline are the two things the
    tree used to call ``finite``:

    * first, with the domain's own uniform draw for candidates: a palette of colours that exist
      at all, which is the "how many distinct values can a policy hold" ablation.
    * after a :class:`Grid`: the same ablation over a discrete world, e.g. 128 of
      FalloutWorld's 441 cells. That case used to be `jax.random.choice`, which says nothing about
      how far apart the kept cells are -- and how far apart they are decides
      whether the draw that consumes them can then place a task's locations a keepout apart.

    Unlike a draw there is no tolerance and no failure: the caller wants the best-separated
    ``num_samples``, not however many clear a threshold. Separation degrades as ``num_samples``
    grows against a fixed domain, so a dataset can be too dense to draw a well-separated subset
    from; that is reported, loudly, by the draw that hits it.

    ``seed`` is the dataset's identity, not the run's: it is fixed in the config so the palette is
    the same for every training seed, which is what makes "colours the policy has seen" mean
    anything.
    """

    def __init__(self, num_samples: int, seed: int = 0, num_candidates: int = 1000):
        if num_samples < 1:
            raise ValueError(
                f"FarthestPoints: num_samples must be >= 1, got {num_samples}."
            )
        self.num_samples = num_samples
        self.seed = seed
        self.num_candidates = num_candidates

    def __call__(self, domain: Domain, values: jax.Array | None) -> jax.Array:
        key = jax.random.key(self.seed)
        if values is None:
            key, key_candidates = jax.random.split(key)
            if self.num_candidates < self.num_samples:
                raise ValueError(
                    f"FarthestPoints over domain {domain.name!r}: num_candidates "
                    f"({self.num_candidates}) must be >= num_samples ({self.num_samples})."
                )
            values = uniform_in(key_candidates, domain, (self.num_candidates,))
        elif self.num_samples > values.shape[0]:
            raise ValueError(
                f"FarthestPoints over domain {domain.name!r}: asked for {self.num_samples} "
                f"values but was handed only {values.shape[0]}. Silently returning fewer would "
                "make the dataset's size depend on what preceded it in the pipeline."
            )
        return farthest_points(key, domain, values, self.num_samples)


def farthest_points(
    key: jax.Array, domain: Domain, candidates: jax.Array, num_points: int
) -> jax.Array:
    """``num_points`` rows of ``candidates``, greedily chosen to be far apart in ``domain``.

    Distance is `Domain.distance`, so a palette over SO(3) is separated by geodesic angle rather
    than by the Euclidean answer, which is wrong at the seam.
    """
    first_idx = jax.random.randint(key, (), 0, candidates.shape[0])
    dists = domain.distance(candidates, candidates[first_idx])
    if num_points == 1:
        return candidates[first_idx][None, :]

    def step(current_dists: jax.Array, _) -> tuple[jax.Array, jax.Array]:
        next_idx = jnp.argmax(current_dists)
        to_next = domain.distance(candidates, candidates[next_idx])
        return jnp.minimum(current_dists, to_next), next_idx

    _, rest = jax.lax.scan(step, dists, None, length=num_points - 1)
    return candidates[jnp.concatenate([first_idx[None], rest])]
