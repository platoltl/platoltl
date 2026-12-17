"""Closed-form kinematics for the Franka Emika Panda, in the grasp-centre frame.

Ported from MuJoCo Playground's `panda_kinematics.py` (Apache-2.0), which adapts He and Liu's
analytical IK (https://github.com/ffall007/franka_analytical_ik). The arm is 7-DOF and so
redundant: the IK takes the seventh joint as an input rather than solving for it, and returns the
unique arm configuration reaching the pose with that wrist angle.

The pose these functions speak in is the grasp centre, `_D7E` along the flange's z-axis, not the
flange and not any site in the MJCF. The environment's `pos` and `rot` predicates read the same
frame, so a target the sampler accepts is a target the IK can be asked for.
"""

import math

import jax
import jax.numpy as jnp
import numpy as np

_PI_2 = math.pi / 2
_PI_4 = math.pi / 4

# Link geometry, metres. `_D7E` reaches the grasp centre between the fingertip pads; the flange
# itself is at 0.107.
_D1 = 0.333
_D3 = 0.316
_D5 = 0.384
_D7E = 0.2104
_A4 = 0.0825
_A7 = 0.088

# The triangle joint 2 -- joint 4 -- joint 6 forms, whose shape fixes the elbow. Side lengths and
# their squares, then the interior angles that stay constant as the arm moves.
_LL24 = 0.10666225
_LL46 = 0.15426225
_L24 = 0.326591870689
_L46 = 0.392762332715
_THETA_H46 = 1.35916951803
_THETA_342 = 1.31542071191
_THETA_46H = 0.211626808766

# Host-side, and converted with `jnp.asarray` where they are used: a `jnp.array` here would
# initialise the accelerator backend at import and grab the whole memory slab.
Q_MIN = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973])
Q_MAX = np.array([2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973])

# The arm configuration a redundancy sweep is seeded from, and the one the vendored scene calls
# home. It picks among usable wrist angles and stands in for an unusable solution. Host-side, like
# the joint limits, so importing this module does not touch the accelerator.
HOME_QPOS = np.array([0.0, 0.3, 0.0, -1.57079, 0.0, 2.0, -0.7853], dtype=np.float32)

# Candidate values of joint 7 `solve_ik_sweep` tries, and `refine_wrist` tries again within one of
# its cells. Absolute rather than relative, unlike the controller's sweep: a caller asking whether a
# pose is reachable at all has no previous command to stay near, so the whole redundancy range is
# admissible.
_Q7_CANDIDATES = 17

# Above this the arm is within a hair of the shoulder singularity, where joint 1 is undetermined
# and `arctan2` on the near-zero horizontal component of `V2P` returns noise.
_SHOULDER_SINGULAR = 0.999

# How far a solution's own forward kinematics may sit from the pose asked for, in metres and in
# rotation-matrix entries. A wrong branch misses by centimetres to metres, so this only has to
# clear the round trip's own error -- which on a GPU is the default TF32 matmul's, three orders
# above the CPU's.
_IK_RESIDUAL_TOL = 1e-3


def _dh_revolute(
    theta: jax.Array | float, alpha: float, a: float, d: float
) -> jax.Array:
    """Homogeneous transform of one revolute joint from its modified-DH parameters."""
    ca, sa = jnp.cos(alpha), jnp.sin(alpha)
    ct, st = jnp.cos(theta), jnp.sin(theta)
    return jnp.asarray(
        [
            [ct, -st, 0.0, a],
            [st * ca, ct * ca, -sa, -d * sa],
            [st * sa, ct * sa, ca, d * ca],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )


def compute_fk(joint_pos: jax.Array) -> jax.Array:
    """Grasp-centre pose as a 4x4 homogeneous transform in the base frame, given `q[:7]`."""
    transforms = [
        _dh_revolute(joint_pos[0], 0.0, 0.0, _D1),
        _dh_revolute(joint_pos[1], -_PI_2, 0.0, 0.0),
        _dh_revolute(joint_pos[2], _PI_2, 0.0, _D3),
        _dh_revolute(joint_pos[3], _PI_2, _A4, 0.0),
        _dh_revolute(joint_pos[4], -_PI_2, -_A4, _D5),
        _dh_revolute(joint_pos[5], _PI_2, 0.0, 0.0),
        _dh_revolute(joint_pos[6], _PI_2, _A7, 0.0),
        # The hand mounts a quarter turn off the flange.
        _dh_revolute(-_PI_4, 0.0, 0.0, _D7E),
    ]
    pose = jnp.identity(4)
    for transform in transforms:
        pose = pose @ transform
    return pose


def _branch_frames(q_ref: jax.Array) -> list[jax.Array]:
    """Cumulative frames of `q_ref` in He's convention, whose geometry picks the IK's branch."""
    c, s = jnp.cos(q_ref), jnp.sin(q_ref)
    links = [
        jnp.array(
            [
                [c[0], -s[0], 0.0, 0.0],
                [s[0], c[0], 0.0, 0.0],
                [0.0, 0.0, 1.0, _D1],
                [0.0, 0.0, 0.0, 1.0],
            ]
        ),
        jnp.array(
            [
                [c[1], -s[1], 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [-s[1], -c[1], 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ]
        ),
        jnp.array(
            [
                [c[2], -s[2], 0.0, 0.0],
                [0.0, 0.0, -1.0, -_D3],
                [s[2], c[2], 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ]
        ),
        jnp.array(
            [
                [c[3], -s[3], 0.0, _A4],
                [0.0, 0.0, -1.0, 0.0],
                [s[3], c[3], 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ]
        ),
        jnp.array(
            [
                [1.0, 0.0, 0.0, -_A4],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ]
        ),
        jnp.array(
            [
                [c[4], -s[4], 0.0, 0.0],
                [0.0, 0.0, 1.0, _D5],
                [-s[4], -c[4], 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ]
        ),
        jnp.array(
            [
                [c[5], -s[5], 0.0, 0.0],
                [0.0, 0.0, -1.0, 0.0],
                [s[5], c[5], 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ]
        ),
    ]
    frames = [links[0]]
    for link in links[1:]:
        frames.append(frames[-1] @ link)
    return frames


def compute_ik(pose: jax.Array, q7: jax.Array, q_ref: jax.Array) -> jax.Array:
    """The seven joint angles putting the grasp centre at `pose` with joint 7 held at `q7`.

    `q_ref` is a reference configuration, used only to choose among the mirrored solution branches
    and to fill in joint 1 at the shoulder singularity; passing the arm's current angles is what
    makes the solution the continuation of where it already is.

    Returns NaN where `pose` is out of reach, and angles outside `Q_MIN`/`Q_MAX` where it is
    reachable only by a configuration the joints forbid. Callers must check both -- see
    `solve_ik`.
    """
    frames = _branch_frames(q_ref)

    # Which side of the wrist's plane the shoulder lies on, and which shoulder solution `q_ref` is
    # on. Both are two-fold ambiguities the closed form cannot resolve on its own.
    v62 = frames[1][:3, 3] - frames[6][:3, 3]
    v6h = frames[4][:3, 3] - frames[6][:3, 3]
    is_case6_0 = jnp.sum(jnp.cross(v6h, v62) * frames[6][:3, 2]) <= 0
    is_case1_1 = q_ref[1] < 0

    q = jnp.zeros(7).at[6].set(q7)

    # Walk back from the grasp centre to joint 6, whose position fixes the arm's triangle.
    rot_ee = pose[:3, :3]
    z_ee = pose[:3, 2]
    p_7 = pose[:3, 3] - _D7E * z_ee
    x_6 = rot_ee @ jnp.array([jnp.cos(q7 - _PI_4), -jnp.sin(q7 - _PI_4), 0.0])
    x_6 = x_6 / jnp.linalg.norm(x_6)
    p_6 = p_7 - _A7 * x_6

    # Joint 4 from the triangle's closure: the shoulder-to-wrist distance is what the elbow sets.
    p_2 = jnp.array([0.0, 0.0, _D1])
    v26 = p_6 - p_2
    ll26 = jnp.sum(v26 * v26)
    l26 = jnp.sqrt(ll26)
    theta246 = jnp.arccos((_LL24 + _LL46 - ll26) / 2.0 / _L24 / _L46)
    q = q.at[3].set(theta246 + _THETA_H46 + _THETA_342 - 2.0 * jnp.pi)

    # Joint 6 from the same triangle, seen from the wrist.
    theta462 = jnp.arccos((ll26 + _LL46 - _LL24) / 2.0 / l26 / _L46)
    theta26h = _THETA_46H + theta462
    d26 = -l26 * jnp.cos(theta26h)

    z_6 = jnp.cross(z_ee, x_6)
    y_6 = jnp.cross(z_6, x_6)
    rot_6 = jnp.column_stack(
        (x_6, y_6 / jnp.linalg.norm(y_6), z_6 / jnp.linalg.norm(z_6))
    )
    v_6_62 = rot_6.T @ -v26

    phi6 = jnp.arctan2(v_6_62[1], v_6_62[0])
    theta6 = jnp.arcsin(d26 / jnp.sqrt(v_6_62[0] ** 2 + v_6_62[1] ** 2))
    q = jnp.where(
        is_case6_0, q.at[5].set(jnp.pi - theta6 - phi6), q.at[5].set(theta6 - phi6)
    )
    # Joint 6's range spans more than pi on the positive side, so a solution can land a full turn
    # outside it and be the same wrist angle.
    q = jnp.where(q[5] <= Q_MIN[5], q.at[5].set(q[5] + 2.0 * jnp.pi), q)
    q = jnp.where(q[5] >= Q_MAX[5], q.at[5].set(q[5] - 2.0 * jnp.pi), q)

    # Joints 1 and 2: where the upper arm has to point for the elbow to land on the triangle.
    theta_p26 = 3.0 * jnp.pi / 2 - theta462 - theta246 - _THETA_342
    theta_p = jnp.pi - theta_p26 - theta26h
    lp6 = l26 * jnp.sin(theta_p26) / jnp.sin(theta_p)

    z_5 = rot_6 @ jnp.array([jnp.sin(q[5]), jnp.cos(q[5]), 0.0])
    v2p = p_6 - lp6 * z_5 - p_2
    l2p = jnp.linalg.norm(v2p)

    singular = jnp.abs(v2p[2] / l2p) > _SHOULDER_SINGULAR
    q = jnp.where(
        singular, q.at[0].set(q_ref[0]), q.at[0].set(jnp.arctan2(v2p[1], v2p[0]))
    )
    q = jnp.where(singular, q.at[1].set(0.0), q.at[1].set(jnp.arccos(v2p[2] / l2p)))
    # The mirrored shoulder solution: joint 1 half a turn round and joint 2 negated.
    q = jnp.where(
        is_case1_1,
        jnp.where(q[0] < 0.0, q.at[0].set(q[0] + jnp.pi), q.at[0].set(q[0] - jnp.pi)),
        q,
    )
    q = jnp.where(singular, q, jnp.where(is_case1_1, q.at[1].set(-q[1]), q))

    # Joint 3 from the upper arm's roll, and joint 5 from the forearm's.
    z_3 = v2p / l2p
    y_3 = -jnp.cross(v26, v2p)
    y_3 = y_3 / jnp.linalg.norm(y_3)
    x_3 = jnp.cross(y_3, z_3)
    c1, s1 = jnp.cos(q[0]), jnp.sin(q[0])
    rot_1 = jnp.array([[c1, -s1, 0.0], [s1, c1, 0.0], [0.0, 0.0, 1.0]])
    c2, s2 = jnp.cos(q[1]), jnp.sin(q[1])
    rot_2 = rot_1 @ jnp.array([[c2, -s2, 0.0], [0.0, 0.0, 1.0], [-s2, -c2, 0.0]])
    x_2_3 = rot_2.T @ x_3
    q = q.at[2].set(jnp.arctan2(x_2_3[2], x_2_3[0]))

    c6, s6 = jnp.cos(q[5]), jnp.sin(q[5])
    rot_5 = rot_6 @ jnp.array([[c6, -s6, 0.0], [0.0, 0.0, -1.0], [s6, c6, 0.0]]).T
    v_5_h4 = rot_5.T @ (p_2 + _D3 * z_3 + _A4 * x_3 - p_6 + _D5 * z_5)
    q = q.at[4].set(-jnp.arctan2(v_5_h4[1], v_5_h4[0]))

    return q


def solve_ik(
    pose: jax.Array, q7: jax.Array, q_ref: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """`compute_ik`, with the solution's usability as a boolean beside it.

    Usable means finite, inside the joint limits, and actually reaching `pose`: on a small
    fraction of poses the closed form picks a branch that satisfies its own equations but lands
    elsewhere, and only the residual catches those. The angles returned are `q_ref` wherever the
    solution is not usable, since NaN must not reach `qpos`.
    """
    q = compute_ik(pose, q7, q_ref)
    reached = compute_fk(jnp.where(jnp.isfinite(q), q, 0.0))
    residual = jnp.max(jnp.abs(reached[:3, :] - pose[:3, :]))
    ok = (
        jnp.all(jnp.isfinite(q))
        & jnp.all(q >= Q_MIN)
        & jnp.all(q <= Q_MAX)
        & (residual < _IK_RESIDUAL_TOL)
    )
    return jnp.where(ok, q, q_ref), ok


def pose_matrix(position: jax.Array, rotation: jax.Array) -> jax.Array:
    """The (4, 4) grasp-centre transform these functions take, from a position and a (3, 3)."""
    return jnp.identity(4).at[:3, :3].set(rotation).at[:3, 3].set(position)


def solve_ik_sweep(
    pose: jax.Array, q_ref: jax.Array, interior: bool = False
) -> tuple[jax.Array, jax.Array]:
    """`solve_ik` over the wrist redundancy: a usable configuration, and whether one exists.

    The seventh joint is an input to the closed form rather than an output, so whether the arm can
    reach a pose at all is a question about the whole sweep -- unreachable means every wrist angle
    failed. Of the usable solutions, the one whose wrist angle is nearest `q_ref`'s is returned;
    the first grid point sits on the range bound, so taking the first usable one would park the
    wrist there. With `interior`, the range bounds themselves are not candidates, so a usable
    result has the wrist strictly inside its range. The returned configuration is `q_ref` when
    none is usable.
    """
    q7_grid = jnp.linspace(Q_MIN[6], Q_MAX[6], _Q7_CANDIDATES)
    if interior:
        q7_grid = q7_grid[1:-1]
    solutions, usable = _solve_grid(pose, q7_grid, q_ref)
    distance = jnp.where(usable, jnp.abs(q7_grid - q_ref[6]), jnp.inf)
    return solutions[jnp.argmin(distance)], jnp.any(usable)


def refine_wrist(pose: jax.Array, q7: jax.Array, q_ref: jax.Array) -> jax.Array:
    """`solve_ik_sweep`'s pick, refined over the grid cell around its wrist angle `q7`.

    Sweeps `_Q7_CANDIDATES` angles across one coarse step either side of `q7`, clipped to the
    range, and returns the usable solution whose smallest distance to any joint bound is largest.
    `q7` is itself a candidate, so a usable pick is never lost and reachability is untouched; a
    pose reachable only on a bound stays there. The pick is farthest from the bounds, not nearest
    `q_ref`: a usable wrist interval ends where some joint meets its bound, so a pick that walked
    toward `q_ref` would stop one fine step short of that joint's stop.
    """
    step = (Q_MAX[6] - Q_MIN[6]) / (_Q7_CANDIDATES - 1)
    q7_grid = jnp.clip(
        q7 + jnp.linspace(-step, step, _Q7_CANDIDATES), Q_MIN[6], Q_MAX[6]
    )
    solutions, usable = _solve_grid(pose, q7_grid, q_ref)
    margin = jnp.minimum(solutions - Q_MIN, Q_MAX - solutions).min(axis=1)
    return solutions[jnp.argmax(jnp.where(usable, margin, -jnp.inf))]


def _solve_grid(
    pose: jax.Array, q7_grid: jax.Array, q_ref: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """`solve_ik` at every angle of `q7_grid`: the solutions and their usable flags."""
    return jax.vmap(solve_ik, in_axes=(None, 0, None))(pose, q7_grid, q_ref)
