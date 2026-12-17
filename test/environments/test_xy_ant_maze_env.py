"""The maze geometry, the Ant maze env's reset draw, step and labels, and its shipped formulas."""

import dataclasses

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from omegaconf import OmegaConf

import platoltl
from platoltl.alg.common.samplers.xy_ant_maze_env.curriculum import (
    make_pred_inst_sampler,
)
from platoltl.environments import registration
from platoltl.environments.environment import Environment
from platoltl.environments.robustness import label_from_margin
from platoltl.environments.xy_ant_maze_env import maze
from platoltl.environments.xy_ant_maze_env import xy_ant_maze_env as xam
from platoltl.environments.xy_ant_maze_env.locomotion import (
    ZeroTorqueController,
    heading_rotation,
)
from platoltl.environments.xy_ant_maze_env.xy_ant_maze_env import XYAntMazeEnv
from test.conftest import REPO_ROOT, declare_new_env_class_traced

_FORMULA_DIR = REPO_ROOT / "conf" / "envs" / "xy_ant_maze_env" / "formulas"
_TORSO_RADIUS = XYAntMazeEnv.default_params.torso_radius
# Float32 slack on a projected disk's clearance, in metres.
_PROJECTION_TOL = 1e-4


def _make(**overrides) -> tuple[XYAntMazeEnv, xam.EnvParams]:
    """The env over six goals. Each parameter set is a legitimately new env class."""
    for method in (Environment.reset, Environment.sample_reset, Environment.step):
        declare_new_env_class_traced(method)
    return platoltl.make("XYAntMazeEnv", {"xy": 6}, **overrides)  # type: ignore[return-value]


@pytest.fixture(scope="module")
def env_and_params():
    return _make()


@pytest.fixture(scope="module")
def batched_reset(env_and_params):
    env, params = env_and_params
    return eqx.filter_jit(
        jax.vmap(lambda k: env.reset(k, None, params), in_axes=0)  # type: ignore[arg-type]
    )


# ---------------------------------------------------------------------------
# Maze geometry
# ---------------------------------------------------------------------------


def test_free_cells_and_walls_partition_the_grid():
    num_free = int((maze.LARGE_MAZE == 0).sum())
    assert num_free == 46
    assert len(maze.FREE_CELLS) == len(maze.FREE_CENTRES) == num_free
    assert len(maze.WALL_LO) == maze.LARGE_MAZE.size - num_free
    assert np.all(maze.FREE_CENTRES >= maze.INTERIOR_LOW)
    assert np.all(maze.FREE_CENTRES <= maze.INTERIOR_HIGH)


def test_clearance_is_positive_at_free_centres_and_negative_at_wall_centres():
    free = jax.vmap(maze.clearance)(jnp.asarray(maze.FREE_CENTRES))
    walls = jax.vmap(maze.clearance)(jnp.asarray((maze.WALL_LO + maze.WALL_HI) / 2))
    # A free cell centre is half a cell from its nearest wall face.
    np.testing.assert_allclose(free, maze.CELL_SIZE / 2, atol=1e-5)
    assert np.all(walls < 0)


def _random_free_points(key: jax.Array, n: int, min_clearance: float) -> jax.Array:
    """`n` uniform interior points at least `min_clearance` from every wall."""
    cand = jax.random.uniform(
        key, (8 * n, 2), minval=maze.INTERIOR_LOW, maxval=maze.INTERIOR_HIGH
    )
    ok = np.asarray(jax.vmap(maze.clearance)(cand)) >= min_clearance
    assert ok.sum() >= n
    return cand[np.flatnonzero(ok)[:n]]


def test_projection_keeps_the_disk_out_of_walls_on_random_walks():
    num_walks, num_steps, max_step = 256, 400, 0.3
    key_start, key_steps = jax.random.split(jax.random.key(0))
    start = _random_free_points(key_start, num_walks, _TORSO_RADIUS)
    steps = jax.random.uniform(
        key_steps, (num_steps, num_walks, 2), minval=-max_step, maxval=max_step
    )
    project = jax.vmap(lambda p, v: maze.project_disk(p, v, _TORSO_RADIUS))

    def body(p, dp):
        p, _ = project(p + dp, dp)
        return p, jax.vmap(maze.clearance)(p)

    _, clearances = jax.jit(lambda p: jax.lax.scan(body, p, steps))(start)
    assert float(clearances.min()) >= _TORSO_RADIUS - _PROJECTION_TOL


def test_projection_resolves_an_inner_corner_and_stops_motion_into_it():
    # Cell (1, 1) has walls above and to its left, meeting at a concave corner.
    corner = np.array([-maze.X_HALF + maze.CELL_SIZE, maze.Y_HALF - maze.CELL_SIZE])
    p = jnp.asarray(corner + np.array([0.2, -0.2]), dtype=jnp.float32)
    v = jnp.array([-1.0, 1.0])
    p_out, v_out = maze.project_disk(p, v, _TORSO_RADIUS)
    np.testing.assert_allclose(
        p_out, corner + np.array([_TORSO_RADIUS, -_TORSO_RADIUS]), atol=1e-5
    )
    np.testing.assert_allclose(v_out, 0.0, atol=1e-6)
    assert float(maze.clearance(p_out)) >= _TORSO_RADIUS - _PROJECTION_TOL


def test_projection_removes_only_the_velocity_component_into_the_wall():
    # Just below the top wall of cell (1, 1); the wall's face is y = Y_HALF - CELL_SIZE.
    face_y = maze.Y_HALF - maze.CELL_SIZE
    p = jnp.array([-18.0, face_y - _TORSO_RADIUS + 0.1])
    p_out, v_out = maze.project_disk(p, jnp.array([0.7, 2.0]), _TORSO_RADIUS)
    np.testing.assert_allclose(p_out, [-18.0, face_y - _TORSO_RADIUS], atol=1e-5)
    np.testing.assert_allclose(v_out, [0.7, 0.0], atol=1e-6)
    # Moving away from a wall it touches keeps its velocity.
    _, v_away = maze.project_disk(p, jnp.array([0.7, -2.0]), _TORSO_RADIUS)
    np.testing.assert_allclose(v_away, [0.7, -2.0], atol=1e-6)
    # Clear of every wall, the projection is the identity.
    centre = jnp.asarray(maze.FREE_CENTRES[0])
    p_free, v_free = maze.project_disk(centre, jnp.array([1.0, 1.0]), _TORSO_RADIUS)
    np.testing.assert_allclose(p_free, centre)
    np.testing.assert_allclose(v_free, [1.0, 1.0])


def test_rays_match_a_brute_force_march():
    num_points, num_angles, ray_range, dt = 64, 16, 12.0, 2e-3
    key_p, key_a = jax.random.split(jax.random.key(1))
    points = _random_free_points(key_p, num_points, 0.05)
    angles = jax.random.uniform(key_a, (num_angles,), maxval=2 * jnp.pi)
    rays = jax.vmap(lambda p: maze.ray_distances(p, angles, ray_range))(points)

    t = jnp.arange(0.0, ray_range, dt)
    dirs = jnp.stack([jnp.cos(angles), jnp.sin(angles)], -1)

    def march(p):
        samples = p[None, None, :] + t[None, :, None] * dirs[:, None, :]
        inside = jax.vmap(jax.vmap(maze.clearance))(samples) < 0
        first = jnp.argmax(inside, axis=-1)
        return jnp.where(jnp.any(inside, axis=-1), t[first], ray_range)

    marched = jax.jit(jax.vmap(march))(points)
    np.testing.assert_allclose(rays, marched, atol=2 * dt)


def test_a_ray_starting_inside_a_wall_reads_zero():
    wall_centre = jnp.asarray((maze.WALL_LO[0] + maze.WALL_HI[0]) / 2)
    angles = jnp.linspace(0.0, 2 * jnp.pi, 8, endpoint=False)
    np.testing.assert_allclose(maze.ray_distances(wall_centre, angles, 12.0), 0.0)


def test_following_next_waypoints_reaches_the_goal_in_the_bfs_path_length():
    num_free = len(maze.FREE_CELLS)
    assert np.all(maze.PATH_LENGTH >= 0), "a free cell cannot reach another"
    for g in range(num_free):
        for s in range(num_free):
            cell, hops = s, 0
            while cell != g:
                nxt = maze.NEXT_HOP[cell, g]
                assert np.abs(maze.FREE_CELLS[nxt] - maze.FREE_CELLS[cell]).sum() == 1
                cell, hops = nxt, hops + 1
                assert hops <= num_free
            assert hops == maze.PATH_LENGTH[s, g]

    # The jnp lookup agrees with the table, and returns the goal itself from the goal's cell.
    centres = jnp.asarray(maze.FREE_CENTRES)
    goal = centres[7] + jnp.array([0.3, -0.4])
    waypoints = jax.vmap(lambda p: maze.next_waypoint(p, goal))(centres)
    expected = maze.FREE_CENTRES[maze.NEXT_HOP[:, 7]]
    expected[7] = np.asarray(goal)
    np.testing.assert_allclose(waypoints, expected)


# ---------------------------------------------------------------------------
# Construction and registration
# ---------------------------------------------------------------------------


def test_registration_and_alphabet():
    assert registration.env_class("XYAntMazeEnv") is XYAntMazeEnv
    alphabet = registration.make_alphabet("XYAntMazeEnv", {"xy": 6})
    assert alphabet.num_propositions == 6
    spec = alphabet.spec("xy")
    assert spec.cap == 1
    assert spec.supply is None
    np.testing.assert_allclose(spec.args[0].low, maze.INTERIOR_LOW)
    np.testing.assert_allclose(spec.args[0].high, maze.INTERIOR_HIGH)


def test_unsupported_params_raise():
    alphabet = registration.make_alphabet("XYAntMazeEnv", {"xy": 1})
    with pytest.raises(ValueError, match="command_frame"):
        XYAntMazeEnv(
            dataclasses.replace(XYAntMazeEnv.default_params, command_frame="torso"),
            alphabet,
        )
    with pytest.raises(ValueError, match="dt="):
        XYAntMazeEnv(dataclasses.replace(XYAntMazeEnv.default_params, dt=0.2), alphabet)


def test_no_controller_path_drives_zero_torque(env_and_params):
    env, _ = env_and_params
    assert isinstance(env.controller, ZeroTorqueController)


# ---------------------------------------------------------------------------
# Goal draw and reset
# ---------------------------------------------------------------------------


def _assert_goals_valid(goals: np.ndarray, params: xam.EnvParams):
    """`goals` (batch, count, 2): clear of walls and pairwise a keepout apart."""
    clear = jax.vmap(jax.vmap(maze.clearance))(jnp.asarray(goals))
    assert float(clear.min()) >= params.goal_wall_clearance - 1e-5
    gaps = np.linalg.norm(goals[:, :, None] - goals[:, None, :], axis=-1)
    off_diagonal = ~np.eye(goals.shape[1], dtype=bool)
    assert gaps[:, off_diagonal].min() >= params.goal_keepout - 1e-5


def test_goal_sampler_respects_wall_clearance_and_keepout(env_and_params):
    env, params = env_and_params
    sampler = make_pred_inst_sampler(env, params, OmegaConf.create({"xy": None}))
    _, pred_inst_params = jax.vmap(sampler.sample)(
        jax.random.split(jax.random.key(2), 256)
    )
    _assert_goals_valid(np.asarray(pred_inst_params.xy.xy_0), params)


def test_goal_sampler_places_pins_at_their_indices(env_and_params):
    env, params = env_and_params
    sampler = make_pred_inst_sampler(env, params, OmegaConf.create({"xy": None}))
    fixed = env.alphabet.build_fixed({"xy": {1: [2.0, 12.0], 4: [18.0, -4.0]}})
    _, pred_inst_params = jax.vmap(lambda k: sampler.sample(k, fixed))(
        jax.random.split(jax.random.key(3), 64)
    )
    goals = np.asarray(pred_inst_params.xy.xy_0)
    np.testing.assert_allclose(goals[:, 1], np.broadcast_to([2.0, 12.0], (64, 2)))
    np.testing.assert_allclose(goals[:, 4], np.broadcast_to([18.0, -4.0], (64, 2)))
    _assert_goals_valid(goals, params)


def test_reset_spawns_clear_of_walls_and_goals(env_and_params, batched_reset):
    env, params = env_and_params
    states, obs = batched_reset(jax.random.split(jax.random.key(4), 512))
    spawn = np.asarray(states.position)
    goals = np.asarray(states.pred_inst_params.xy.xy_0)
    _assert_goals_valid(goals, params)
    clear = np.asarray(jax.vmap(maze.clearance)(jnp.asarray(spawn)))
    assert clear.min() >= params.spawn_wall_clearance
    to_goals = np.linalg.norm(goals - spawn[:, None, :], axis=-1)
    assert to_goals.min() >= params.goal_keepout
    np.testing.assert_allclose(np.linalg.norm(states.data.qpos[:, 3:7], axis=-1), 1.0)
    np.testing.assert_allclose(states.height, float(env._home_qpos[2]))
    assert np.all(np.abs(np.asarray(obs.features.position)) <= 1.0)


# ---------------------------------------------------------------------------
# Step and labels
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_jit_vmap_step_runs_under_zero_torque_and_keeps_the_torso_out_of_walls(
    env_and_params, batched_reset
):
    env, params = env_and_params
    num_envs, num_steps = 8, 20
    states, _ = batched_reset(jax.random.split(jax.random.key(5), num_envs))
    step = eqx.filter_jit(
        jax.vmap(lambda k, s, a: env.step(k, s, a, params))  # type: ignore[arg-type]
    )
    space = env.action_space(params)
    for i in range(num_steps):
        keys = jax.random.split(jax.random.key(100 + i), num_envs)
        actions = jax.vmap(space.sample)(keys)
        transition = step(keys, states, actions)
        states = transition.state
        clear = jax.vmap(maze.clearance)(states.position)
        assert float(clear.min()) >= params.torso_radius - _PROJECTION_TOL
        for leaf in jax.tree.leaves(transition.observation.features):
            assert leaf.shape[0] == num_envs
            assert np.all(np.isfinite(np.asarray(leaf)))
    assert transition.observation.features.rays.shape == (num_envs, params.num_rays)
    np.testing.assert_allclose(
        np.linalg.norm(states.command[:, :2], axis=-1) <= params.max_lin_vel + 1e-5,
        True,
    )
    np.testing.assert_allclose(states.command[:, 2], 0.0)


def test_world_commands_reach_the_controller_in_the_heading_frame():
    # Heading +y: a world +x command is the torso's -y.
    np.testing.assert_allclose(
        heading_rotation(jnp.pi / 2) @ jnp.array([1.0, 0.0]),
        [0.0, -1.0],
        atol=1e-6,
    )


def test_propositions_hold_where_robustness_is_nonnegative(
    env_and_params, batched_reset
):
    env, params = env_and_params
    num_envs = 256
    states, _ = batched_reset(jax.random.split(jax.random.key(6), num_envs))
    goals = states.pred_inst_params.xy.xy_0
    # Torso placed around goal 0, inside and outside its tolerance.
    offsets = jax.random.uniform(
        jax.random.key(7), (num_envs,), maxval=2 * params.goal_radius
    )
    angle = jax.random.uniform(jax.random.key(8), (num_envs,), maxval=2 * jnp.pi)
    placed = goals[:, 0] + offsets[:, None] * jnp.stack(
        [jnp.cos(angle), jnp.sin(angle)], -1
    )
    states = eqx.tree_at(
        lambda s: s.data.qpos, states, states.data.qpos.at[:, 0:2].set(placed)
    )

    def truth(state):
        indices = env.compute_propositions(state, params)
        return jnp.any(
            indices[:, None] == jnp.arange(env.alphabet.num_propositions)[None, :],
            axis=0,
        )

    held = jax.vmap(truth)(states)
    margins = jax.vmap(lambda s: env.compute_robustness(s, params))(states)
    np.testing.assert_array_equal(held, label_from_margin(margins))
    np.testing.assert_array_equal(held[:, 0], offsets <= params.goal_radius)


# ---------------------------------------------------------------------------
# Shipped formula sets
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["example"])
def test_formula_pins_are_clear_separated_and_have_no_straight_path_between_them(
    name: str,
):
    cfg = OmegaConf.load(_FORMULA_DIR / f"{name}.yaml")
    pins = OmegaConf.to_container(cfg.fixed_params)["xy"]  # type: ignore[index]
    counts = registration.counts_for_formulas(
        "XYAntMazeEnv", list(cfg.formulas), {"xy": pins}
    )
    assert counts == {"xy": len(pins)}
    params = XYAntMazeEnv.default_params
    goals = jnp.asarray([pins[i] for i in sorted(pins)], dtype=jnp.float32)
    _assert_goals_valid(np.asarray(goals)[None], params)
    s = jnp.linspace(0.0, 1.0, 200)
    for a in range(len(goals)):
        for b in range(a + 1, len(goals)):
            line = goals[a] + s[:, None] * (goals[b] - goals[a])
            assert float(jax.vmap(maze.clearance)(line).min()) < params.torso_radius, (
                f"the torso fits along the straight line from goal {a} to goal {b}"
            )
