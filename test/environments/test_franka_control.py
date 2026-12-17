"""The Cartesian controller moves the grasp centre where it is told, or not at all."""

from collections.abc import Callable

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from platoltl.environments.franka_cubes_env.control import ArmController
from platoltl.environments.franka_cubes_env.kinematics import compute_fk
from platoltl.utils.rotation import quat_to_matrix, so3_exp

POS_LOW = (0.25, -0.32, 0.02)
POS_HIGH = (0.77, 0.32, 0.50)
MAX_JOINT_STEP = 0.5
HOME = jnp.array([0.0, 0.3, 0.0, -1.57079, 0.0, 2.0, -0.7853])


def _controller() -> Callable[..., tuple[jax.Array, jax.Array]]:
    """Jitted, because these tests drive it a step at a time as the environment will."""
    return eqx.filter_jit(ArmController(POS_LOW, POS_HIGH, MAX_JOINT_STEP))


def test_an_increment_moves_the_grasp_centre_by_that_increment() -> None:
    """The action is a displacement of the commanded pose, and the solver must honour it."""
    controller = _controller()
    # Small enough that twenty of them stay inside the workspace box, which would clip them.
    step = jnp.array([-0.005, 0.003, -0.004])
    q_cmd = HOME
    for _ in range(20):
        q_cmd, found = controller(q_cmd, step, jnp.zeros(3))
        assert bool(found)

    start = np.asarray(compute_fk(HOME))[:3, 3]
    end = np.asarray(compute_fk(q_cmd))[:3, 3]
    assert np.allclose(end - start, 20 * np.asarray(step), atol=1e-3)


def test_a_rotation_increment_turns_the_tool_about_base_axes() -> None:
    """The rotation channel is base-frame, in the frame `rot` targets are given in."""
    controller = _controller()
    rotation = jnp.array([0.0, 0.0, 0.1])
    q_cmd, found = controller(HOME, jnp.zeros(3), rotation)
    assert bool(found)

    home = np.asarray(compute_fk(HOME))[:3, :3]
    increment = np.asarray(quat_to_matrix(so3_exp(rotation)))
    achieved = np.asarray(compute_fk(q_cmd))[:3, :3]
    assert np.allclose(achieved, increment @ home, atol=1e-3)
    # The tool frame is not aligned with the base here, so the two composition orders disagree and
    # the assertion above can tell them apart.
    assert not np.allclose(increment @ home, home @ increment, atol=1e-3)


def test_no_joint_moves_further_than_the_step_bound() -> None:
    """The bound is what keeps a solution across a singularity from slamming the arm.

    Every candidate the solver ranks is a pose that reaches the target, including ones on the
    far side of an elbow flip, so reachability alone would let one through.
    """
    controller = _controller()
    actions = jax.random.uniform(
        jax.random.PRNGKey(0), (64, 6), minval=-1.0, maxval=1.0
    )
    q_cmd = HOME
    for action in actions:
        previous = q_cmd
        q_cmd, _ = controller(q_cmd, action[:3] * 0.02, action[3:6] * 0.1)
        assert np.abs(np.asarray(q_cmd - previous)).max() <= MAX_JOINT_STEP + 1e-6


def test_the_command_is_held_where_the_pose_cannot_be_reached() -> None:
    """A refused increment leaves the arm where it was, and says so."""
    controller = _controller()
    # A half turn about the tool axis in one step: reachable as a pose, but not without moving
    # joints further than the bound allows.
    q_cmd, found = controller(HOME, jnp.zeros(3), jnp.array([0.0, 0.0, jnp.pi]))
    assert not bool(found)
    assert jnp.allclose(q_cmd, HOME)


def test_the_commanded_position_stays_inside_the_workspace_box() -> None:
    """`pos` targets are drawn from this box, so the tip must not be commanded out of it."""
    controller = _controller()
    q_cmd = HOME
    for _ in range(60):
        q_cmd, _ = controller(q_cmd, jnp.array([0.03, 0.03, -0.03]), jnp.zeros(3))
    position = np.asarray(compute_fk(q_cmd))[:3, 3]
    assert np.all(position >= np.asarray(POS_LOW) - 1e-3)
    assert np.all(position <= np.asarray(POS_HIGH) + 1e-3)
