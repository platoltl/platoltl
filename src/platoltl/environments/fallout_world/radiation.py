"""The FalloutWorld radiation-field generator.

A world is built around its predicate instances, not sampled and then read back: the locations and
the radiation thresholds are drawn first, a requested world type says which locations must be over
which threshold, and this module produces a field that realises that. Four stages:

1. ambient plateau mesas -- rotated elliptical smoothstep plateaus combined by ``max``, so heights
   never stack and the field keeps a readable "regions, not bumps" character;
2. corrective forcing kernels -- one per world-type bit (plus the agent spawn), from the same mesa
   family and at ambient sizes, so a correction is not visibly a correction;
3. plan-then-carve reachability -- a below-threshold location that is walled off gets a route
   planned across ground no above-threshold location has reserved, and a tapered trough carved
   along it;
4. sub-threshold decoy mesas, added last and bounded below the threshold, so "is there a blob here"
   stops answering "is it hot".

Two numbers are load-bearing and are not free parameters.

The separation floor is 5.0, the Euclidean clearance implied by ``coord``'s keepout. That keepout is
Manhattan (7.0 as shipped) because moves are axis-aligned, while everything carved here is a
Euclidean footprint, so the two are not the same number: on the integer lattice the tightest pair at
Manhattan 7 is (4, 3), hence 5.0. Everything that must fit strictly between two locations is
budgeted against that floor, never against a sampled minimum -- a forcing kernel above all, since
one that could reach a neighbouring location's cell would make the correction pass order-dependent
and could undo a bit already set. ``coord`` is integral, so a location draw lands on the lattice and
the separation the draw enforces is the separation this module gets. A continuous draw truncated to
cells would not give that, and every budget here would have to be taken against a smaller floor.

The erosion radius is derived, ``2 * trough_half_width``, and must not be declared. Only the
location cell carries a world-type bit, so the only thing that can break a bit is the trough's taper
support, which is zero beyond ``2 * half``; the kernel footprint needs no protection. Because
``2 * erosion <= floor`` (4.0 <= 5.0), two protection discs can never merge, which keeps stranding
negligible.

Only above-threshold locations reserve ground. Carving only lowers the field, so it cannot break a
below-threshold location's bit, nor the agent's cold spawn.

Everything here iterates the bit axis, never a location axis, so an alphabet with zero locations and
one with zero radiation thresholds are the same empty iteration rather than two special cases.
"""

import jax
import jax.numpy as jnp
import numpy as np

# 4-connected neighbourhood, in (row, col). numpy, not jnp: a module-level `jnp.array` runs a device
# transfer at import time, force-initialising the GPU backend (and, with preallocation on, taking
# the whole memory slab) the moment `platoltl` is imported. Converted at the use site.
_NEIGHBOURS = np.array([[1, 0], [-1, 0], [0, 1], [0, -1]], dtype=np.int32)


def _grid(grid_size: int) -> tuple[jax.Array, jax.Array]:
    """Row and column index arrays, both ``(G, G)``."""
    axis = jnp.arange(grid_size, dtype=jnp.float32)
    return jnp.meshgrid(axis, axis, indexing="ij")


def _mesa(  # noqa: PLR0913
    rows: jax.Array,
    cols: jax.Array,
    centre_row: jax.Array,
    centre_col: jax.Array,
    semi_major: jax.Array,
    semi_minor: jax.Array,
    angle: jax.Array,
    plateau: jax.Array,
    height: jax.Array,
) -> jax.Array:
    """One rotated elliptical plateau: flat at ``height`` out to ``plateau``, smooth to 0 at 1.

    The whole field is built from this one primitive -- ambient blobs, forcing kernels and decoys
    differ only in how their arguments are drawn. That is deliberate: a corrective kernel drawn
    from a different family would be recognisable *as* a correction, and the world type would be
    readable off the field's texture rather than off its values.

    ``height=0`` returns zeros everywhere, which is what lets an inactive blob be a gated element
    of a fixed-size batch rather than a skipped loop iteration.
    """
    d_row, d_col = rows - centre_row, cols - centre_col
    u = d_row * jnp.cos(angle) + d_col * jnp.sin(angle)
    v = -d_row * jnp.sin(angle) + d_col * jnp.cos(angle)
    radius = jnp.sqrt((u / semi_major) ** 2 + (v / semi_minor) ** 2)
    t = jnp.clip((radius - plateau) / (1.0 - plateau), 0.0, 1.0)
    return height * (1.0 - (3.0 * t**2 - 2.0 * t**3))


def _dilate(mask: jax.Array) -> jax.Array:
    """The 4-connected neighbours of ``mask``, with the grid edge treated as empty."""
    return (
        jnp.roll(mask, 1, 0).at[0].set(False)
        | jnp.roll(mask, -1, 0).at[-1].set(False)
        | jnp.roll(mask, 1, 1).at[:, 0].set(False)
        | jnp.roll(mask, -1, 1).at[:, -1].set(False)
    )


def _flood(passable: jax.Array, start: jax.Array) -> jax.Array:
    """Cells 4-connected to ``start`` through ``passable``. ``start`` itself must be passable.

    An iterative dilation under ``lax.while_loop``, not a Python stack, because every caller of
    this module runs under ``vmap``.
    """
    seen = (
        jnp.zeros_like(passable)
        .at[start[0], start[1]]
        .set(passable[start[0], start[1]])
    )

    def grow(carry):
        seen, _ = carry
        return ((seen | _dilate(seen)) & passable, seen)

    seen, _ = jax.lax.while_loop(
        lambda c: jnp.any(c[0] != c[1]), grow, (seen, jnp.zeros_like(seen))
    )
    return seen


def _distances(passable: jax.Array, start: jax.Array) -> jax.Array:
    """Hop distance from ``start`` through ``passable``; unreachable cells hold ``unreachable()``.

    The distance *field* rather than a parent map: a backtrace can then step to any neighbour one
    hop closer, which needs no per-cell storage and no Python dict.
    """
    far = unreachable(passable.shape[0])
    dist = jnp.full(passable.shape, far, dtype=jnp.int32)
    dist = dist.at[start[0], start[1]].set(
        jnp.where(passable[start[0], start[1]], 0, far)
    )

    def relax(carry):
        dist, _ = carry
        neighbour = jnp.minimum(
            jnp.minimum(
                jnp.roll(dist, 1, 0).at[0].set(far),
                jnp.roll(dist, -1, 0).at[-1].set(far),
            ),
            jnp.minimum(
                jnp.roll(dist, 1, 1).at[:, 0].set(far),
                jnp.roll(dist, -1, 1).at[:, -1].set(far),
            ),
        )
        stepped = jnp.minimum(dist, jnp.minimum(neighbour + 1, far))
        return (jnp.where(passable, stepped, far), dist)

    dist, _ = jax.lax.while_loop(
        lambda c: jnp.any(c[0] != c[1]), relax, (dist, jnp.full_like(dist, far + 1))
    )
    return dist


def unreachable(grid_size: int) -> int:
    """The sentinel `_distances` fills unreachable cells with: one more than any real path."""
    return grid_size * grid_size


def _trough_at(
    field: jax.Array,
    cell: jax.Array,
    level: jax.Array,
    half_width: float,
    rows: jax.Array,
    cols: jax.Array,
) -> jax.Array:
    """Lower the field towards ``level`` around one path cell, tapering to nothing at ``2 * half``.

    Only ever lowers (the ``minimum``), which is what makes carving safe for every below-threshold
    bit and for the agent spawn, and why only above-threshold locations need protecting.
    """
    distance = jnp.hypot(rows - cell[0], cols - cell[1])
    taper = jnp.clip(1.0 - (distance - half_width) / half_width, 0.0, 1.0)
    blended = jnp.where(taper > 0, level, field) * taper + field * (1.0 - taper)
    return jnp.minimum(field, blended)


def _carve_route(  # noqa: PLR0913
    field: jax.Array,
    dist: jax.Array,
    start: jax.Array,
    target: jax.Array,
    active: jax.Array,
    level: jax.Array,
    half_width: float,
    rows: jax.Array,
    cols: jax.Array,
) -> jax.Array:
    """Walk ``target -> start`` down the distance field, carving a trough at each cell.

    ``active`` gates the whole walk: when it is false the loop runs zero iterations and the field
    comes back untouched, so "this location did not need a route" and "this location had none" are
    both handled without a branch.
    """
    grid_size = field.shape[0]
    offsets = jnp.asarray(_NEIGHBOURS)

    def cond(carry):
        cell, _, steps = carry
        return active & jnp.any(cell != start) & (steps < grid_size * grid_size)

    def body(carry):
        cell, field, steps = carry
        field = _trough_at(field, cell, level, half_width, rows, cols)
        # Clipping keeps out-of-bounds neighbours in range by duplicating an interior cell. That is
        # safe for the argmin: a duplicate carries a distance >= dist[cell], while a genuine parent
        # carries dist[cell] - 1, so a parent always wins.
        candidates = jnp.clip(cell + offsets, 0, grid_size - 1)
        nearest = jnp.argmin(dist[candidates[:, 0], candidates[:, 1]])
        return (candidates[nearest], field, steps + 1)

    _, field, _ = jax.lax.while_loop(cond, body, (target, field, jnp.int32(0)))
    return field


def _blobs(  # noqa: PLR0913
    key: jax.Array,
    field: jax.Array,
    count: int,
    height_low: jax.Array,
    height_high: jax.Array,
    params,
    rows: jax.Array,
    cols: jax.Array,
) -> jax.Array:
    """Add a fixed-size batch of independently-gated ambient mesas, combined by ``max``.

    Ambient blobs and decoys are the same draw at different heights: above the threshold band for
    the former, below it for the latter. Both are `max`-combined, so the only thing separating them
    is their height bound -- which makes the decoys' inertness an invariant rather than a clamp.
    """
    keys = jax.random.split(key, 8)
    shape = (count,)
    active = jax.random.bernoulli(keys[0], params.blob_prob, shape)
    centre_row = jax.random.uniform(keys[1], shape, maxval=field.shape[0] - 1.0)
    centre_col = jax.random.uniform(keys[2], shape, maxval=field.shape[1] - 1.0)
    semi_major = jax.random.uniform(
        keys[3], shape, minval=params.blob_size_min, maxval=params.blob_size_max
    )
    aspect = jax.random.uniform(
        keys[4], shape, minval=params.blob_aspect_min, maxval=params.blob_aspect_max
    )
    angle = jax.random.uniform(keys[5], shape, maxval=jnp.pi)
    plateau = jax.random.uniform(
        keys[6], shape, minval=params.blob_plateau_min, maxval=params.blob_plateau_max
    )
    height = jax.random.uniform(keys[7], shape, minval=height_low, maxval=height_high)
    height = jnp.where(active, height, 0.0)

    mesas = jax.vmap(_mesa, in_axes=(None, None, 0, 0, 0, 0, 0, 0, 0))(
        rows,
        cols,
        centre_row,
        centre_col,
        semi_major,
        semi_major / aspect,
        angle,
        plateau,
        height,
    )
    # `initial` is not decoration: `max` over a zero-length blob axis raises without it.
    return jnp.maximum(field, jnp.max(mesas, axis=0, initial=0.0))


def sample_field(  # noqa: PLR0913
    key: jax.Array,
    params,
    loc_cells: jax.Array,
    init_cell: jax.Array,
    thresholds: jax.Array,
    bit_loc: np.ndarray,
    bit_threshold: np.ndarray,
    world_type: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Build one radiation field realising ``world_type``, and say whether it succeeded.

    Args:
        loc_cells: ``(n_loc, 2)`` integer cells.
        init_cell: ``(2,)`` the agent's spawn cell.
        thresholds: ``(n_rad,)`` the radiation thresholds this world's tasks may name.
        bit_loc / bit_threshold: for each world-type bit, which location and which threshold it is
            about. Read off `Alphabet.world_bits`, never recomputed as ``i * n_rad + j``: the
            alphabet owns that layout, and a second derivation of it will drift from it.
        world_type: ``(n_bits,)`` bools -- must location ``bit_loc[b]`` exceed ``bit_threshold[b]``?

    Returns:
        ``(field, ok)``. ``ok`` is the conjunction of every invariant the field is supposed to
        satisfy, checked rather than argued: it is a retry signal, and the caller escalates to
        an error only after exhausting its attempts.
    """
    grid_size = params.grid_size
    rows, cols = _grid(grid_size)
    margin = params.margin
    key_ambient, key_force, key_decoy = jax.random.split(key, 3)

    # `initial` makes the zero-threshold alphabet fall out rather than branch: no threshold means
    # nothing can be "hot", and +inf turns every hot/cold test below into the vacuous answer.
    min_threshold = jnp.min(thresholds, initial=jnp.inf)
    # What a carved trough is lowered to, and the ceiling on a decoy's height. Clamped so the
    # zero-threshold case stays a finite, harmless number instead of propagating infinities.
    cold_level = jnp.minimum(min_threshold, 1.0) - margin

    # --- 1. ambient mesas, all above the threshold band ---------------------------------------
    field = _blobs(
        key_ambient,
        jnp.zeros((grid_size, grid_size), dtype=jnp.float32),
        params.max_blobs,
        jnp.minimum(min_threshold, 1.0 - margin) + margin,
        1.0,
        params,
        rows,
        cols,
    )

    # --- 2. corrective kernels, one per bit, plus the agent spawn ------------------------------
    # The agent joins as an extra *cold* target so it can never start over a threshold. It adds no
    # protection disc: carving only lowers the field, so it cannot undo a cold cell.
    target_cells = jnp.concatenate([loc_cells[jnp.asarray(bit_loc)], init_cell[None]])
    target_thresholds = jnp.concatenate(
        [thresholds[jnp.asarray(bit_threshold)], min_threshold[None]]
    )
    target_hot = jnp.concatenate([world_type, jnp.zeros((1,), bool)])

    def force(i, carry):
        field, key = carry
        key, k_size, k_aspect, k_angle, k_plateau, k_height = jax.random.split(key, 6)
        cell = target_cells[i]
        threshold, want_hot = target_thresholds[i], target_hot[i]
        value = field[cell[0], cell[1]]
        # Capped below the separation floor (5.0), so a kernel can never reach a
        # neighbouring location's cell. That is what makes this pass order-independent.
        semi_major = jax.random.uniform(
            k_size, minval=params.kernel_size_min, maxval=params.kernel_size_max
        )
        aspect = jax.random.uniform(
            k_aspect, minval=params.blob_aspect_min, maxval=params.blob_aspect_max
        )
        angle = jax.random.uniform(k_angle, maxval=jnp.pi)
        plateau = jax.random.uniform(
            k_plateau, minval=params.blob_plateau_min, maxval=params.blob_plateau_max
        )
        shape = (semi_major, semi_major / aspect, angle, plateau)

        raised = jnp.maximum(
            field,
            _mesa(
                rows,
                cols,
                *cell.astype(jnp.float32),
                *shape,
                jax.random.uniform(
                    k_height,
                    minval=jnp.minimum(threshold, 1.0 - margin) + margin,
                    maxval=1.0,
                ),
            ),
        )
        # A subtractive kernel is the same mesa inverted: 1 at the rim (where `minimum` is inert)
        # falling to the wanted ceiling at the centre. The ceiling is *this bit's* threshold, not
        # the global minimum -- the two coincide at one threshold and must not be conflated at two.
        lowered = jnp.minimum(
            field,
            1.0
            - _mesa(
                rows,
                cols,
                *cell.astype(jnp.float32),
                *shape,
                1.0 - (jnp.minimum(threshold, 1.0) - margin),
            ),
        )
        field = jnp.where(
            want_hot & (value < threshold + margin),
            raised,
            jnp.where(~want_hot & (value > threshold - margin), lowered, field),
        )
        return (field, key)

    field, _ = jax.lax.fori_loop(0, target_cells.shape[0], force, (field, key_force))

    # --- 3. plan-then-carve reachability -------------------------------------------------------
    # A location is protected iff *some* bit demands it be hot. Scattered through `bit_loc` rather
    # than assumed parallel to the location axis, which is what keeps the multi-threshold layout
    # correct here without a reshape.
    n_loc = loc_cells.shape[0]
    loc_hot = (
        jnp.zeros((n_loc,), jnp.int8)
        .at[jnp.asarray(bit_loc)]
        .max(world_type.astype(jnp.int8))
        > 0
    )
    erosion = 2.0 * params.trough_half_width  # DERIVED; see the module docstring
    to_loc = jnp.hypot(
        rows[None] - loc_cells[:, 0, None, None],
        cols[None] - loc_cells[:, 1, None, None],
    )
    carvable = ~((to_loc <= erosion) & loc_hot[:, None, None]).any(axis=0)
    # Loop-invariant: the route plan depends on the locations, their bits and the spawn -- never on
    # the field. Computing it once is not an optimisation, it is the statement that carving one
    # trough cannot invalidate another's plan.
    route_dist = _distances(carvable, init_cell)
    far = unreachable(grid_size)

    def carve(i, carry):
        field, stranded = carry
        target = loc_cells[i]
        reached = _flood(field < min_threshold, init_cell)[target[0], target[1]]
        needs_route = ~loc_hot[i] & ~reached
        has_route = route_dist[target[0], target[1]] < far
        field = _carve_route(
            field,
            route_dist,
            init_cell,
            target,
            needs_route & has_route,
            cold_level,
            params.trough_half_width,
            rows,
            cols,
        )
        return (field, stranded | (needs_route & ~has_route))

    field, stranded = jax.lax.fori_loop(0, n_loc, carve, (field, jnp.zeros((), bool)))

    # --- 4. decoys, added last and provably inert ----------------------------------------------
    # Bounded at `cold_level`, so `max` cannot lift any cell over a threshold: hot bits only ever
    # rise, cold bits and the carved troughs stay put. The bound *is* the invariant -- no clamp.
    field = _blobs(
        key_decoy, field, params.max_decoys, margin, cold_level, params, rows, cols
    )

    # --- verify, rather than trust the argument ------------------------------------------------
    bits_ok = jnp.all(
        (field[target_cells[:-1, 0], target_cells[:-1, 1]] >= target_thresholds[:-1])
        == world_type
    )
    spawn_cold = field[init_cell[0], init_cell[1]] < min_threshold
    cold_reachable = _flood(field < min_threshold, init_cell)
    reach_ok = jnp.all(cold_reachable[loc_cells[:, 0], loc_cells[:, 1]] | loc_hot)
    # `F rad` needs somewhere to go. Vacuous when no threshold exists, which `isinf` says without
    # a branch on the alphabet's shape.
    has_hot = jnp.isinf(min_threshold) | jnp.any(field >= min_threshold)

    ok = bits_ok & spawn_cold & reach_ok & has_hot & ~stranded
    return field, ok
