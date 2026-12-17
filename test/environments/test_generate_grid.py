import jax.numpy as jnp

from platoltl.utils.grid_utils import (
    generate_checkerboard_grid,
    generate_grid,
    generate_grid_intervals,
)


def test_generate_grid_1d():
    grid = generate_grid(dim=1, n=7, offset=0.2, interval=0.1)
    flat = grid.reshape(-1, grid.shape[-1])
    assert flat.shape == (7, 1)
    assert jnp.allclose(flat[0], jnp.array([0.2]))


def test_generate_grid_2d():
    grid = generate_grid(dim=2, n=5, offset=0.0, interval=2.0)
    flat = grid.reshape(-1, grid.shape[-1])
    assert flat.shape == (25, 2)


def test_generate_grid_3d():
    grid = generate_grid(dim=3, n=5, offset=0.0, interval=0.25)
    flat = grid.reshape(-1, grid.shape[-1])
    assert flat.shape == (125, 3)


def test_generate_grid_heterogeneous():
    grid = generate_grid(
        dim=3,
        n=[6, 5, 5],
        offset=[0.0, 0.0, 0.0],
        interval=[100.0, 0.25, 2.0],
    )
    flat = grid.reshape(-1, grid.shape[-1])
    assert flat.shape == (150, 3)


def test_generate_checkerboard_grid():
    grid_even = generate_checkerboard_grid(
        dim=2, n=9, offset=0.0, interval=1.0, invert=False
    )
    grid_odd = generate_checkerboard_grid(
        dim=2, n=9, offset=0.0, interval=1.0, invert=True
    )
    # Even and odd should be disjoint and cover the full grid
    assert grid_even.shape[0] + grid_odd.shape[0] == 81
    assert grid_even.shape[1] == 2


def test_generate_grid_intervals():
    intervals = generate_grid_intervals(dim=3, n=5, offset=0.1, interval=0.2)
    flat = intervals.reshape(-1, intervals.shape[-1])
    # Each interval is (lower, upper), so last dim is 2
    assert flat.shape[-1] == 2
    # Lower should be <= upper
    assert jnp.all(flat[:, 0] <= flat[:, 1])
