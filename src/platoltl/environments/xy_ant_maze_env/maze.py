"""The static maze: wall geometry, a disk-against-wall projection, ray casts and route tables.

The grid is a numpy constant, so every array derived from it is a trace-time constant. World
coordinates put the grid's centre at the origin with rows running down the y axis: cell `(i, j)`
spans `x in [j*CELL_SIZE - X_HALF, (j+1)*CELL_SIZE - X_HALF]` and has its top edge at
`y = Y_HALF - i*CELL_SIZE`.
"""

from collections import deque

import jax
import jax.numpy as jnp
import numpy as np

# 1 = wall, 0 = free. The gymnasium-robotics `LARGE_MAZE` layout.
LARGE_MAZE = np.array(
    [
        [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
        [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1],
        [1, 0, 1, 1, 0, 1, 0, 1, 0, 1, 0, 1],
        [1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1],
        [1, 0, 1, 1, 1, 1, 0, 1, 1, 1, 0, 1],
        [1, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 1],
        [1, 1, 0, 1, 0, 1, 0, 1, 0, 1, 1, 1],
        [1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1],
        [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    ],
    dtype=np.int8,
)

CELL_SIZE = 4.0
NUM_ROWS, NUM_COLS = LARGE_MAZE.shape
X_HALF = NUM_COLS * CELL_SIZE / 2
Y_HALF = NUM_ROWS * CELL_SIZE / 2

# The box inside the outer wall ring; every free point lies in it.
INTERIOR_LOW = np.array([-X_HALF + CELL_SIZE, -Y_HALF + CELL_SIZE], dtype=np.float32)
INTERIOR_HIGH = np.array([X_HALF - CELL_SIZE, Y_HALF - CELL_SIZE], dtype=np.float32)

# Ray directions closer than this to an axis are nudged off it, so the slab test never forms 0 * inf.
_RAY_EPS = 1e-9
# Outside distance below which a point counts as on a box's surface, where the outward normal is
# the face normal rather than a direction to the nearest point.
_SURFACE_EPS = 1e-9
_PROJECTION_ITERS = 3


def cell_centre(i: int, j: int) -> tuple[float, float]:
    """World-frame centre of grid cell `(i, j)`."""
    return (j + 0.5) * CELL_SIZE - X_HALF, Y_HALF - (i + 0.5) * CELL_SIZE


def _wall_boxes() -> tuple[np.ndarray, np.ndarray]:
    cells = np.argwhere(LARGE_MAZE == 1)
    lo = np.stack(
        [cells[:, 1] * CELL_SIZE - X_HALF, Y_HALF - (cells[:, 0] + 1) * CELL_SIZE],
        axis=-1,
    )
    return lo.astype(np.float32), (lo + CELL_SIZE).astype(np.float32)


# One axis-aligned box per wall cell, `(num_walls, 2)` each.
WALL_LO, WALL_HI = _wall_boxes()

# Free cells as `(i, j)`, row-major, and the index of each grid cell in that list (-1 for a wall).
FREE_CELLS = np.argwhere(LARGE_MAZE == 0)
FREE_CENTRES = np.array(
    [cell_centre(int(i), int(j)) for i, j in FREE_CELLS], dtype=np.float32
)
FREE_INDEX = np.full(LARGE_MAZE.shape, -1, dtype=np.int32)
FREE_INDEX[FREE_CELLS[:, 0], FREE_CELLS[:, 1]] = np.arange(len(FREE_CELLS))


def _box_sdf(p: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Signed distance from `p` to every wall box, and each box's outward unit normal at `p`.

    Outside a box the normal points from its nearest point to `p`; inside, or on the surface, it is
    the face normal of the least-penetrated axis.
    """
    lo, hi = jnp.asarray(WALL_LO), jnp.asarray(WALL_HI)
    centre, half = (lo + hi) / 2, (hi - lo) / 2
    q = p - centre
    d = jnp.abs(q) - half
    outside_vec = p - jnp.clip(p, lo, hi)
    outside = jnp.linalg.norm(outside_vec, axis=-1)
    inside = jnp.minimum(jnp.max(d, axis=-1), 0.0)
    sdf = outside + inside

    axis = jnp.argmax(d, axis=-1)
    face = jax.nn.one_hot(axis, 2) * jnp.sign(jnp.take_along_axis(q, axis[:, None], -1))
    on_or_in = outside < _SURFACE_EPS
    normal = jnp.where(
        on_or_in[:, None],
        face,
        outside_vec / jnp.where(on_or_in, 1.0, outside)[:, None],
    )
    return sdf, normal


def clearance(p: jax.Array) -> jax.Array:
    """Signed distance from point `p` (2,) to the nearest wall; negative inside a wall."""
    return jnp.min(_box_sdf(p)[0])


def project_disk(p: jax.Array, v: jax.Array, r: float) -> tuple[jax.Array, jax.Array]:
    """Push a disk of radius `r` centred at `p` out of the walls, removing inward velocity.

    Each of a fixed number of passes moves the disk along the outward normal of the box it
    penetrates deepest until it touches that box, and removes the component of `v` into it.
    """

    def one_pass(_, carry):
        p, v = carry
        sdf, normal = _box_sdf(p)
        k = jnp.argmin(sdf)
        n = normal[k]
        contact = sdf[k] < r
        p = jnp.where(contact, p + n * (r - sdf[k]), p)
        v = jnp.where(contact, v - jnp.minimum(0.0, v @ n) * n, v)
        return p, v

    return jax.lax.fori_loop(0, _PROJECTION_ITERS, one_pass, (p, v))


def ray_distances(p: jax.Array, angles: jax.Array, max_range: float) -> jax.Array:
    """Distance from `p` (2,) to the first wall along each world-frame angle, clipped to `max_range`.

    A ray starting inside a wall reads 0.
    """
    lo, hi = jnp.asarray(WALL_LO), jnp.asarray(WALL_HI)
    d = jnp.stack([jnp.cos(angles), jnp.sin(angles)], axis=-1)  # (num_rays, 2)
    d = jnp.where(jnp.abs(d) < _RAY_EPS, _RAY_EPS, d)
    inv = 1.0 / d[:, None, :]  # (num_rays, 1, 2)
    t1 = (lo[None] - p) * inv
    t2 = (hi[None] - p) * inv
    t_near = jnp.max(jnp.minimum(t1, t2), axis=-1)  # (num_rays, num_walls)
    t_far = jnp.min(jnp.maximum(t1, t2), axis=-1)
    hit = (t_near <= t_far) & (t_far >= 0.0)
    t = jnp.where(hit, jnp.maximum(t_near, 0.0), jnp.inf)
    return jnp.minimum(jnp.min(t, axis=-1), max_range)


def cell_of(p: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Grid cell `(i, j)` containing `p`, clipped onto the grid."""
    i = jnp.floor((Y_HALF - p[..., 1]) / CELL_SIZE).astype(jnp.int32)
    j = jnp.floor((p[..., 0] + X_HALF) / CELL_SIZE).astype(jnp.int32)
    return jnp.clip(i, 0, NUM_ROWS - 1), jnp.clip(j, 0, NUM_COLS - 1)


def bfs_distances(goal_cell: tuple[int, int]) -> np.ndarray:
    """Shortest 4-connected path length, in cells, from every grid cell to `goal_cell`.

    Walls and cells that cannot reach the goal read -1.
    """
    dist = np.full(LARGE_MAZE.shape, -1, dtype=np.int32)
    if LARGE_MAZE[goal_cell] != 0:
        raise ValueError(f"Goal cell {goal_cell} is a wall; pick a free cell.")
    dist[goal_cell] = 0
    queue = deque([goal_cell])
    while queue:
        i, j = queue.popleft()
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            ni, nj = i + di, j + dj
            if (
                0 <= ni < NUM_ROWS
                and 0 <= nj < NUM_COLS
                and LARGE_MAZE[ni, nj] == 0
                and dist[ni, nj] < 0
            ):
                dist[ni, nj] = dist[i, j] + 1
                queue.append((ni, nj))
    return dist


def _route_tables() -> tuple[np.ndarray, np.ndarray]:
    """All-pairs path lengths and next hops over free cells, indexed `[from, to]`."""
    num_free = len(FREE_CELLS)
    path_len = np.zeros((num_free, num_free), dtype=np.int32)
    next_hop = np.zeros((num_free, num_free), dtype=np.int32)
    for g, (gi, gj) in enumerate(FREE_CELLS):
        dist = bfs_distances((int(gi), int(gj)))
        path_len[:, g] = dist[FREE_CELLS[:, 0], FREE_CELLS[:, 1]]
        for s, (si, sj) in enumerate(FREE_CELLS):
            if s == g:
                next_hop[s, g] = g
                continue
            for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                ni, nj = si + di, sj + dj
                if FREE_INDEX[ni, nj] >= 0 and dist[ni, nj] == dist[si, sj] - 1:
                    next_hop[s, g] = FREE_INDEX[ni, nj]
                    break
    return path_len, next_hop


PATH_LENGTH, NEXT_HOP = _route_tables()


def next_waypoint(p: jax.Array, goal: jax.Array) -> jax.Array:
    """The point to head for from `p` on a shortest cell route to `goal`, both (2,).

    The centre of the next cell on the route, or `goal` itself once `p` shares its cell. Either
    point lying in a wall resolves to an arbitrary free cell; callers pass free-space points.
    """
    src = jnp.asarray(FREE_INDEX)[cell_of(p)]
    dst = jnp.asarray(FREE_INDEX)[cell_of(goal)]
    src, dst = jnp.maximum(src, 0), jnp.maximum(dst, 0)
    hop = jnp.asarray(NEXT_HOP)[src, dst]
    return jnp.where(src == dst, goal, jnp.asarray(FREE_CENTRES)[hop])
