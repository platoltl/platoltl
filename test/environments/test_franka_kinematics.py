"""The ported Panda kinematics agree with MuJoCo, and report unusable solutions as unusable."""

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
import pytest

from platoltl.environments.assets import PANDA_SCENE, asset_path
from platoltl.environments.franka_cubes_env import kinematics as kin


@pytest.fixture(scope="module")
def model() -> mujoco.MjModel:
    return mujoco.MjModel.from_xml_path(str(asset_path(PANDA_SCENE)))


def _random_configurations(n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.uniform(np.asarray(kin.Q_MIN), np.asarray(kin.Q_MAX), size=(n, 7))


def test_fk_lands_on_the_grasp_centre(model: mujoco.MjModel) -> None:
    """The pose `compute_fk` returns is the midpoint of the fingertip pads, in MuJoCo's frame.

    This is what makes a `pos` target the sampler drew a place the fingers can close around,
    and it is not the `gripper` site, which sits several millimetres off.
    """
    data = mujoco.MjData(model)
    for q in _random_configurations(32, seed=0):
        data.qpos[:7] = q
        data.qpos[7:9] = 0.04
        mujoco.mj_forward(model, data)
        pose = np.asarray(kin.compute_fk(jnp.asarray(q)))

        pad_midpoint = 0.5 * (
            data.geom("left_finger_pad").xpos + data.geom("right_finger_pad").xpos
        )
        assert np.linalg.norm(pose[:3, 3] - pad_midpoint) < 5e-4
        # Orientation has no such offset: the hand is one rigid body.
        assert (
            np.abs(pose[:3, :3] - data.site("gripper").xmat.reshape(3, 3)).max() < 1e-5
        )


def test_a_usable_ik_solution_reaches_the_pose_it_was_asked_for() -> None:
    """`solve_ik`'s flag is a promise about the solution, not merely about its joint limits.

    The closed form has branches that satisfy their own equations while landing centimetres
    away, so a flag that only checked NaN and joint limits would pass them through.
    """
    solve = jax.jit(kin.solve_ik)
    usable = 0
    for q in _random_configurations(128, seed=1):
        pose = kin.compute_fk(jnp.asarray(q))
        solution, ok = solve(pose, jnp.asarray(q[6]), jnp.asarray(q))
        if not bool(ok):
            continue
        usable += 1
        reached = np.asarray(kin.compute_fk(solution))
        assert np.linalg.norm(reached[:3, 3] - np.asarray(pose)[:3, 3]) < 1e-3
        assert np.all(np.asarray(solution) >= np.asarray(kin.Q_MIN))
        assert np.all(np.asarray(solution) <= np.asarray(kin.Q_MAX))
    # Asked for its own configuration back, the solver should nearly always find one.
    assert usable > 0.9 * 128


def test_an_unreachable_pose_returns_the_reference_rather_than_nan() -> None:
    """NaN out of the closed form must not reach `qpos`, where it would destroy the episode."""
    q_ref = jnp.zeros(7).at[3].set(-1.5)
    pose = jnp.identity(4).at[:3, 3].set(jnp.array([3.0, 0.0, 1.0]))
    solution, ok = kin.solve_ik(pose, jnp.asarray(0.0), q_ref)
    assert not bool(ok)
    assert jnp.allclose(solution, q_ref)


def test_the_sweep_picks_the_usable_wrist_angle_nearest_the_seed() -> None:
    """Of the wrist angles that solve a pose, `solve_ik_sweep` returns the one nearest the seed's.

    The sweep's first grid point is the wrist's range bound, so a sweep that took the first
    usable candidate would answer a quarter of reachable poses with the wrist on its stop.
    """
    grid = jnp.linspace(kin.Q_MIN[6], kin.Q_MAX[6], kin._Q7_CANDIDATES)
    swept = jax.jit(jax.vmap(kin.solve_ik, in_axes=(None, 0, None)))
    sweep = jax.jit(kin.solve_ik_sweep)
    seed = jnp.asarray(kin.HOME_QPOS)
    checked = 0
    for target in _random_configurations(64, seed=4):
        pose = kin.compute_fk(jnp.asarray(target))
        solution, ok = sweep(pose, seed)
        _, usable = swept(pose, grid, seed)
        assert bool(ok) == bool(jnp.any(usable))
        if not bool(ok):
            continue
        checked += 1
        usable_angles = np.asarray(grid)[np.asarray(usable)]
        nearest = usable_angles[np.argmin(np.abs(usable_angles - float(seed[6])))]
        assert float(solution[6]) == pytest.approx(float(nearest), abs=1e-5)
    assert checked > 16


def test_the_interior_sweep_keeps_the_wrist_off_its_bounds_and_accepts_no_extra_pose() -> (
    None
):
    """With `interior`, `solve_ik_sweep` drops the two bound angles from its grid: a usable result
    never has the wrist on a bound, and every pose it accepts the full sweep accepts too. A reset
    drawn through it is therefore strictly inside the range once its wrist is refined, with no
    second rejection loop."""
    sweep = jax.jit(kin.solve_ik_sweep)
    interior = jax.jit(lambda pose, seed: kin.solve_ik_sweep(pose, seed, interior=True))
    seed = jnp.asarray(kin.HOME_QPOS)
    lo, hi = float(kin.Q_MIN[6]), float(kin.Q_MAX[6])
    accepted = dropped = 0
    for target in _random_configurations(128, seed=6):
        pose = kin.compute_fk(jnp.asarray(target))
        _, full_ok = sweep(pose, seed)
        solution, ok = interior(pose, seed)
        assert not (bool(ok) and not bool(full_ok))
        dropped += bool(full_ok) and not bool(ok)
        if not bool(ok):
            continue
        accepted += 1
        assert lo < float(solution[6]) < hi
    assert accepted > 64
    assert dropped > 0


def test_refining_the_wrist_keeps_the_pose_and_never_moves_nearer_a_bound() -> None:
    """`refine_wrist` re-sweeps the grid cell around the coarse pick: it still reaches the pose,
    stays inside the range, and its smallest distance to any joint bound is at least the coarse
    pick's, which is one of its candidates. A pick that walked toward the seed's wrist angle
    instead would stop one fine step short of whichever joint ends the usable interval."""
    sweep = jax.jit(kin.solve_ik_sweep)
    refine = jax.jit(kin.refine_wrist)
    seed = jnp.asarray(kin.HOME_QPOS)
    lo, hi = np.asarray(kin.Q_MIN), np.asarray(kin.Q_MAX)
    moved = 0
    for target in _random_configurations(64, seed=5):
        pose = kin.compute_fk(jnp.asarray(target))
        coarse, ok = sweep(pose, seed)
        if not bool(ok):
            continue
        fine = np.asarray(refine(pose, coarse[6], seed))
        reached = np.asarray(kin.compute_fk(jnp.asarray(fine)))
        assert np.linalg.norm(reached[:3, 3] - np.asarray(pose)[:3, 3]) < 1e-3
        assert np.all(fine >= lo) and np.all(fine <= hi)
        coarse_margin = np.minimum(
            np.asarray(coarse) - lo, hi - np.asarray(coarse)
        ).min()
        fine_margin = np.minimum(fine - lo, hi - fine).min()
        assert fine_margin >= coarse_margin - 1e-6
        moved += abs(float(fine[6] - coarse[6])) > 1e-6
    assert moved > 0


def test_sweeping_the_seventh_joint_reaches_poses_a_frozen_one_cannot() -> None:
    """Joint 7 is an input to the IK, so freezing it discards most of the workspace.

    The controller sweeps it per step for this reason; a change that reverts to passing the
    current angle would still track position at a fixed orientation and hide the loss.
    """
    grid = jnp.linspace(kin.Q_MIN[6], kin.Q_MAX[6], 17)
    frozen = jax.jit(kin.solve_ik)
    swept = jax.jit(jax.vmap(kin.solve_ik, in_axes=(None, 0, None)))

    targets = _random_configurations(64, seed=2)
    references = _random_configurations(64, seed=3)
    frozen_hits = 0
    swept_hits = 0
    for target, reference in zip(targets, references, strict=True):
        pose = kin.compute_fk(jnp.asarray(target))
        q_ref = jnp.asarray(reference)
        frozen_hits += int(bool(frozen(pose, q_ref[6], q_ref)[1]))
        swept_hits += int(bool(jnp.any(swept(pose, grid, q_ref)[1])))

    assert swept_hits > 2 * frozen_hits
