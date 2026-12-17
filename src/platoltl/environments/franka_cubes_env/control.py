"""The low-level layer under the LTL policy: Cartesian pose increment in, joint targets out.

The arm's actuators are position servos, so the layer is closed-form inverse kinematics rather
than a loop: it turns the pose the policy asks the grasp centre to move to into the seven angles
that put it there. Arithmetic, no learned weights, so there is nothing to train or ship.

The increment applies to the pose last commanded, never to the pose the arm has reached. A servo
lags, and integrating the lag back into the command would make the same action mean a different
motion depending on how loaded the arm is.
"""

import equinox as eqx
import jax
import jax.numpy as jnp

from platoltl.environments.franka_cubes_env.kinematics import (
    Q_MAX,
    Q_MIN,
    compute_fk,
    solve_ik,
)
from platoltl.utils.rotation import quat_to_matrix, so3_exp

# Candidate values of joint 7 tried per step, spread over what `max_joint_step` allows it to move.
# The IK takes the seventh joint as an input rather than solving for it, so a frozen one discards
# most of the workspace; the sweep is what buys it back. Odd, so the current angle is always among
# the candidates and holding the wrist still is always on the table. Cost is one 4x4 kinematic
# chain per candidate, against a physics step.
_Q7_CANDIDATES = 17


class ArmController(eqx.Module):
    """Tracks a commanded grasp-centre pose, resolving the arm's redundancy per step.

    Constructed from the box the `pos` predicate is drawn in, so the reachable region the
    controller enforces and the region targets come from are one declaration.
    """

    q7_offsets: jax.Array  # (_Q7_CANDIDATES,) offsets from the current joint 7 to try
    pos_low: jax.Array  # (3,)
    pos_high: jax.Array  # (3,)
    max_joint_step: float

    def __init__(
        self,
        pos_low: tuple[float, ...],
        pos_high: tuple[float, ...],
        max_joint_step: float,
    ):
        self.q7_offsets = jnp.linspace(-max_joint_step, max_joint_step, _Q7_CANDIDATES)
        self.pos_low = jnp.asarray(pos_low, dtype=jnp.float32)
        self.pos_high = jnp.asarray(pos_high, dtype=jnp.float32)
        self.max_joint_step = max_joint_step

    def __call__(
        self, q_cmd: jax.Array, translation: jax.Array, rotation: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        """The next commanded arm angles, and whether the increment could be honoured.

        `translation` is metres and `rotation` a rotation vector, both in the base frame and
        already in physical units. Where no solution exists the command is held, so a policy
        asking for a pose the arm cannot take stays where it is rather than being thrown -- and
        the flag says so, which is what the observation reports.
        """
        pose = compute_fk(q_cmd)
        position = jnp.clip(pose[:3, 3] + translation, self.pos_low, self.pos_high)
        # Composed on the left, so the increment turns the tool about base axes rather than its
        # own. Both channels then read in the frame the `pos` and `rot` targets are given in, and
        # neither depends on how the end-effector frame is calibrated.
        orientation = quat_to_matrix(so3_exp(rotation)) @ pose[:3, :3]
        target = jnp.identity(4).at[:3, :3].set(orientation).at[:3, 3].set(position)

        # The redundancy parameter is swept around where it already is, not over its whole range:
        # every joint the null space moves is bounded by `max_joint_step` too, so a candidate a
        # long way off in joint 7 is one the filter below would throw away anyway.
        q7 = jnp.clip(q_cmd[6] + self.q7_offsets, Q_MIN[6], Q_MAX[6])
        solutions, reachable = jax.vmap(solve_ik, in_axes=(None, 0, None))(
            target, q7, q_cmd
        )
        # How far each candidate moves the joint the servo would have to chase hardest. It both
        # ranks the candidates and rejects them: a solution on the far side of a singularity
        # reaches the pose and would slam the arm to get there.
        jump = jnp.max(jnp.abs(solutions - q_cmd), axis=-1)
        usable = reachable & (jump <= self.max_joint_step)
        best = jnp.argmin(jnp.where(usable, jump, jnp.inf))
        found = jnp.any(usable)
        return jnp.where(found, solutions[best], q_cmd), found
