"""A Franka Emika Panda over a floor of coloured cubes, in MJX.

Three predicates. ``pos(x, y, z)`` and ``rot(r, p, y)`` name where the grasp centre -- the point
between the fingertips -- is to be and how it is to be oriented; ``has(r, g, b)`` names a cube
colour the gripper is to be holding. The first two are artificial, so nothing bounds how many a
task names; the third is real, so the world must stock the colour.

The action is a Cartesian increment on the commanded grasp-centre pose, resolved by the analytical
inverse kinematics in `control.py`, plus a discrete open/close for the gripper. That keeps the
continuous part in the same space `pos` and `rot` are defined in.

Nothing here terminates: the arm cannot leave its workspace and there is nothing to fall off.
"""

import itertools
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, NamedTuple, override

import equinox as eqx
import jax
import jax.numpy as jnp
import mujoco
import numpy as np
from jax import lax

from platoltl.environments import environment, spaces
from platoltl.environments.assets import PANDA_SCENE, asset_path
from platoltl.environments.environment import ResetOptions
from platoltl.environments.franka_cubes_env.control import ArmController
from platoltl.environments.franka_cubes_env.kinematics import (
    HOME_QPOS,
    compute_fk,
    pose_matrix,
    refine_wrist,
    solve_ik_sweep,
)
from platoltl.environments.mjx_utils import (
    WARP_BUDGET_WORLDS,
    mjx_select_state,
    mjx_traj_state,
    put_model_and_data_source,
    rest_gravity_bias,
    subtree_mask,
)
from platoltl.environments.param_sampling import sample_separated_uniform
from platoltl.environments.predicates import (
    Domain,
    Metric,
    PredicateSpec,
    inset_by_margin,
)
from platoltl.environments.robustness import nearest_admitted_margin, tolerance_margin
from platoltl.utils.mjx_quiet import mjx
from platoltl.utils.rotation import (
    geodesic_angle,
    matrix_to_quat,
    matrix_to_sixd,
    quat_to_matrix,
    rpy_to_matrix,
    rpy_to_quat,
)

if TYPE_CHECKING:
    from platoltl.environments.renderer.renderer import BaseRenderer

# Where the grasp centre may be commanded, in the arm's base frame. Playground's cartesian clip,
# and a property of this arm rather than of any task: the reach envelope cuts only the far corners
# of it, and the near face clears the base's own collision geoms. The `pos` domain is this box, so
# a target is nameable exactly where the tip can be sent.
_REACH_LOW = (0.25, -0.32, 0.02)
_REACH_HIGH = (0.77, 0.32, 0.50)

# Diagonal of that box, metres. A `has` whose colour no cube carries takes this as its margin, which
# has to be worse than the approach any cube that does exist could offer.
_REACH_SPAN = math.dist(_REACH_LOW, _REACH_HIGH)

# Half-extents of a cube and the height of its centre at rest on the floor. Cubic, so every face
# pair is the same grasp and no orientation is preferred. There is no table: `mjx_scene.xml` is a
# ground plane at z=0 with the arm at the origin.
_CUBE_HALF = (0.025, 0.025, 0.025)
_CUBE_REST_Z = _CUBE_HALF[2]
_CUBE_MASS = 0.1
# Contact slots for the cubes, which share one condim-6 group: four per cube standing on the floor,
# plus eight for the two fingertips and a spare manifold for cubes that touch. MJX evicts a full
# group by penetration depth, so a group left short drops the grasp in favour of a cube that has
# sunk further into the floor.
_CONTACT_SLOTS_BASE = 12
_CONTACT_SLOTS_PER_CUBE = 4
# A cube's bounding sphere. The spawn clearance test works in the grasp-centre frame, where a cube
# has no fixed orientation, so it is the cube's half-diagonal rather than any one half-extent.
_CUBE_BOUND_RADIUS = math.dist((0.0, 0.0, 0.0), _CUBE_HALF)

# The finger geoms that press on a grasped cube.
_FINGER_PADS = ("left_finger_pad", "right_finger_pad")

# The body the gripper hangs off. Its subtree is what a spawn must keep out of the cubes.
_GRIPPER_ROOT = "hand"

# Widths of one free joint's slice of `qpos` and `qvel`: position + quaternion, and the twist.
_FREE_JOINT_QPOS = 7
_FREE_JOINT_QVEL = 6

# The arm's own slice of `qpos`: seven joints, then the two fingers, whose second is held to the
# first by an equality constraint.
_NUM_ARM_JOINTS = 7
_NUM_FINGERS = 2
_ARM_QPOS = _NUM_ARM_JOINTS + _NUM_FINGERS
# Same width in `qvel`, since every one of them is a hinge.
_ARM_QVEL = _ARM_QPOS

# Commanded opening of one finger, metres: the actuator's `ctrlrange` bounds, which are the
# joint's own travel. Closing commands the fingers shut rather than commanding past shut, so a
# close onto nothing settles at its target and presses on nothing.
_GRIPPER_MAX = 0.04
_GRIPPER_CLOSED = 0.0

# Finger servo gain, N/m. High enough that any object wider than `grip_force / _FINGER_KP` leaves
# a standing error the force cap saturates, so grip strength is `grip_force` rather than a
# function of the object's width. Below that width the press tapers off to nothing at contact.
_FINGER_KP = 2000.0

# The finger actuator, whose control is a target opening in metres. Its gain is overwritten with
# `_FINGER_KP` at compile time, so the vendored value does not decide the grip.
_GRIPPER_ACTUATOR = "actuator8"

# Fraction of `grip_force` the fingers must be pressing against for a gripper commanded closed to
# count as stalled. A close onto nothing settles at its target pressing on nothing, so the reaction
# is what separates an object from empty air. The threshold clears the reaction transmitted through
# the finger-to-finger equality while the fingers are still travelling under a saturated actuator.
_STALL_FORCE_FRAC = 0.5

# Where a cube's centre must sit, in the grasp-centre frame, for the fingers to have acquired a hold
# on it that survives being carried; metres. The pads squeeze along the frame's y and so centre the
# cube there themselves, which is why that bound is the tight one; x is free, bounded by how much of
# the pad face is still on the cube. z is the approach axis and is signed: a centre past the grasp
# centre is a cube gripped near its rim, with correspondingly less of it between the pads and the
# edge it creeps out over.
_GRASP_SQUEEZE_TOL = 0.002
_GRASP_FREE_TOL = 0.011
_GRASP_APPROACH_LOW = -0.009
_GRASP_APPROACH_HIGH = 0.003

# Name of the connect equality holding cube `i` to the hand, one per cube. Present only when
# `freeze_grasped_cube` is set: an inactive equality still costs its rows in the constraint solve.
_LOCK_EQUALITY = "cube{}_lock"

# Continuous action: [dx, dy, dz, drx, dry, drz]. The gripper is the discrete channel.
_ACTION_DIM = 6
# Discrete action: 0 opens the gripper, 1 closes it.
_GRIP_CLOSE = 1

# The 6D continuous rotation representation: the first two columns of the rotation matrix.
_SIXD_DIM = 6

# Joint speed one observation unit stands for, radians per second. Covers the 99th percentile of
# what full-amplitude random commands drive the arm to, so ordinary motion uses most of the range
# without a thrashing policy running far off the end of it.
_ARM_QVEL_SCALE = 4.0

# Where the wrist camera looks, in the grasp-centre frame. Its z-axis runs from the flange out
# between the fingertips, so the optical axis is the approach direction.
_CAMERA_AXIS = (0.0, 0.0, 1.0)

# What the camera reports: the target's colour, the offset to it, its relative orientation, and
# whether there is a target at all.
_DETECTED_DIM = 3 + 3 + _SIXD_DIM + 1

# Guard on the direction the cone test normalises by, metres. A cube centred on the grasp centre
# has no direction, and is admitted rather than divided by.
_CAMERA_EPS = 1e-6


def _cube_symmetries() -> np.ndarray:
    """The 24 rotations carrying a cube onto itself, (24, 3, 3).

    The signed permutation matrices of determinant +1. Generated rather than tabulated, and
    host-side: a `jnp.array` here would grab the accelerator's memory slab at import.
    """
    mats = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1.0, -1.0), repeat=3):
            matrix = np.zeros((3, 3))
            for row, (column, sign) in enumerate(zip(perm, signs, strict=True)):
                matrix[row, column] = sign
            if round(float(np.linalg.det(matrix))) == 1:
                mats.append(matrix)
    return np.stack(mats)


# A uniformly coloured cube's 24 images are identical to a camera, so the orientation it can report
# is the one modulo this group -- see `_detected`.
_CUBE_SYMMETRIES = _cube_symmetries()

_MAX_SAMPLING_ITERS = 1000

# How far below zero a `has` margin is held while the gripper is merely near a matching cube.
# Being on one is not holding it, so approach alone must not read as `has` under `H(0) = 1`.
# Small, so it withholds satisfaction without flattening the approach it caps.
_CARRY_MOAT = 1e-3

# Tolerance on `dt == timestep * sim_substeps`, which compares two declared constants.
_DT_TOL = 1e-9


def _draw_until(
    key: jax.Array, propose: Callable[[jax.Array], tuple[jax.Array, jax.Array]]
) -> tuple[jax.Array, jax.Array]:
    """Redraw from `propose` until it accepts, giving up after `_MAX_SAMPLING_ITERS`.

    `propose` returns its candidate and whether that candidate is acceptable. The returned flag is
    the last candidate's, so a caller that cannot tolerate an exhausted draw must test it.

    Under `vmap` this runs until every lane has accepted, so each lane costs the slowest lane's
    trip count: keep whatever a lane pays per trip small.
    """

    def cond(carry):
        _key, _value, ok, it = carry
        return jnp.logical_and(~ok, it < _MAX_SAMPLING_ITERS)

    def body(carry):
        key, _value, _ok, it = carry
        key, sub = jax.random.split(key)
        value, ok = propose(sub)
        return key, value, ok, it + 1

    key, sub = jax.random.split(key)
    value, ok = propose(sub)
    _, value, ok, _ = lax.while_loop(cond, body, (key, value, ok, jnp.int32(0)))
    return value, ok


@dataclass(frozen=True)
class EnvParams(environment.EnvParams):
    # Cube stock. `num_colors` is `has`'s supply, so it bounds how many colours a task may name;
    # `cubes_per_color` widens the world without widening the alphabet. Both default to 0: a task
    # that names `has` must say how many colours the world holds, and `validate_supply` says so.
    num_colors: int
    cubes_per_color: int
    # Fraction of the `pos` box's extent kept clear of its edges when placing cubes. Separate from
    # `pos_margin` by house convention: one inset serving both would tie where a target may be
    # named to where a cube may rest.
    spawn_margin: float
    # Centre separation between two cubes, metres. Wide enough that the gripper can descend between
    # neighbours without touching either.
    cube_keepout: float
    # Fractional margin on the `pos` domain. The face toward the floor overrides it with the height
    # of a resting cube's centre, so a task can name "at the cube on the floor".
    pos_margin: float
    # One pair per subspace, each owned by its own `Domain`; metres, radians and colour are not the
    # same quantity. `*_keepout` are full separations, not half-radii.
    pos_tol: float
    pos_keepout: float
    rot_tol: float
    rot_keepout: float
    rgb_tol: float
    rgb_keepout: float
    # Which cube a stalled gripper is holding: the nearest one whose centre is within
    # `grasp_radius` of the grasp centre. It has to cover every offset a real grasp settles at, or
    # a carried cube stops reading as held part-way through the carry.
    grasp_radius: float
    # What a closed gripper presses with, newtons, and for how many control steps after a flip the
    # gripper drops requests to flip back, so flips land at least `gripper_dwell_steps + 1` apart.
    # The force is a squeeze cap: the finger servo
    # saturates against whatever it meets, so it does not track a position and grip strength does
    # not depend on the object's width.
    grip_force: float
    gripper_dwell_steps: int
    # Whether a cube the fingers have acquired is held to the hand by an equality constraint until
    # they open. MuJoCo's friction is velocity-level and has no stiction, so a grasp the fingers are
    # crushing still creeps out from between them under a sustained load; this stands in for the
    # stiction, at the cost of a grip that cannot be lost by carrying badly.
    freeze_grasped_cube: bool
    # Ablation switch: whether the gripper command is scored only where the dwell has elapsed. Off,
    # the policy is credited for the commands the dwell discards.
    mask_inert_gripper_action: bool
    # The cubes' contact model: `cube_condim` is the cubes' MuJoCo contact dimensionality,
    # `cube_friction` their (slide, spin, roll) coefficients and `pad_friction` the finger pads'.
    # A contact takes the larger condim and the larger of each coefficient of its two geoms, so
    # the pads' spin and roll resist a held cube rotating in the fingers without reaching the
    # floor. A cube whose roll coefficient exceeds its half-width can rest on an edge at any tilt.
    # At condim 3 the spin and roll coefficients are ignored.
    cube_condim: int
    cube_friction: tuple[float, float, float]
    pad_friction: tuple[float, float, float]
    # The wrist camera's frustum: how far it sees, metres, and its half-angle off the approach axis,
    # radians. A cube is in view when it is inside both. At `camera_fov_angle = pi` the cone is a
    # sphere and the camera stops depending on where the gripper points. Both are measured from
    # `camera_setback` back along the approach axis from the grasp centre, which must exceed the
    # reach of a grasp, or a cube in the fingers falls outside the frustum it is centred on. The
    # offset the camera reports stays measured from the grasp centre, where a grasp zeroes it.
    camera_fov_radius: float
    camera_fov_angle: float
    camera_setback: float
    # Ablation switch: whether closing on nothing costs the sight of the world. On, fingers that
    # have stopped at the stall width report no target; fingers stopped on a cube still see it,
    # from the step they stop rather than from the end of the dwell.
    camera_blind_when_empty: bool
    # Ablation switch: whether the acquisition test is reported alongside the hold it precedes. On,
    # the observation says the fingers are placed to carry the nearest cube away before they shut
    # on it; off, that is only learnable from the outcome of shutting. Adds one entry to the arm
    # block, so a model trained either way loads only against the same setting.
    observe_graspable: bool
    # Physics steps per control step. `dt` is the control step; the MJCF's own timestep is the
    # physics step, and the two must divide. The inverse kinematics run once per control step, not
    # per physics step: they produce a setpoint the joint servos then track.
    dt: float
    sim_substeps: int
    # What one action unit buys: metres of translation and radians of rotation per control step.
    max_pos_step: float
    max_rot_step: float
    # How far any one joint may move in a control step. Bounds the inverse kinematics' choice of
    # branch as well as its redundancy sweep, so a solution across a singularity cannot slam the
    # arm.
    max_joint_step: float
    # Which MJX implementation steps the physics: "jax" (XLA, any backend) or "warp" (MuJoCo-Warp
    # CUDA kernels, GPU only). Task-visible behaviour is identical, but trajectories are not
    # bit-comparable across implementations.
    mjx_impl: str
    # Warp contact budgets, ignored under "jax"; 0 derives each from the cube count. `naconmax` is
    # the contact-slot pool shared by ALL concurrently vmapped worlds, `njmax` is per world.
    # Undersizing is loud: warp prints an `nefc overflow` line per world per step.
    naconmax: int
    njmax: int
    # Concurrent worlds the derived `naconmax` covers. Entry points set it to the realised count
    # (seeds * envs in training, episodes * batch chunks in eval) via `make_env`.
    warp_worlds: int


def _stiff_finger_servo(model: Any, actuator: int, gain: float) -> None:
    """Retune the finger servo in place to gain `gain`, keeping its damping.

    The vendored actuator is affine: ``gainprm[0] * ctrl + biasprm[1] * q + biasprm[2] * qvel``,
    so a position servo needs `biasprm[1]` to be the negated gain.
    """
    model.actuator_gainprm[actuator, 0] = gain
    model.actuator_biasprm[actuator, 1] = -gain


def build_model(
    num_cubes: int,
    grip_force: float,
    condim: int,
    friction: Sequence[float],
    pad_friction: Sequence[float],
    freeze_grasped_cube: bool = False,
) -> mujoco.MjModel:
    """Compile the vendored arm and floor with `num_cubes` free-floating cubes added.

    The cubes carry `condim` and `friction`, the finger pads `pad_friction`.

    The cubes are stacked in a row at rest height; every reset overwrites their free joints, so
    where they are attached does not survive `materialise`. Their colour is not a model property:
    it is drawn per episode and lives in `EnvState`, the same way `RGBZoneEnv` carries its zones'.

    The finger actuator is retuned to press: its control range is widened below the joint limit and
    its closing force capped at `grip_force`. Opening keeps the vendored force, so a release is
    never slower than the grip is gentle.

    The scene's contact budget is rewritten to scale with `num_cubes`, since the vendored figure is
    a constant and the cubes are added here.

    Under `freeze_grasped_cube` each cube also gets an inactive connect equality to the hand, which
    `_step` activates for the cube in the fingers. Both its anchors are zeroed: the compiler derives
    the second from the pose the model was compiled in, and `_step` overwrites the first with where
    the cube actually was when the fingers closed on it.
    """
    spec = mujoco.MjSpec.from_file(str(asset_path(PANDA_SCENE)))
    for i in range(num_cubes):
        body = spec.worldbody.add_body(name=f"cube{i}", pos=[0.0, 0.0, _CUBE_REST_Z])
        body.add_freejoint(name=f"cube{i}_free")
        body.add_geom(
            name=f"cube{i}_geom",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=list(_CUBE_HALF),
            condim=condim,
            friction=list(friction),
            mass=_CUBE_MASS,
            rgba=[0.5, 0.5, 0.5, 1.0],
        )
    if freeze_grasped_cube:
        for i in range(num_cubes):
            equality = spec.add_equality()
            equality.name = _LOCK_EQUALITY.format(i)
            equality.type = mujoco.mjtEq.mjEQ_CONNECT
            equality.objtype = mujoco.mjtObj.mjOBJ_BODY
            equality.name1 = _GRIPPER_ROOT
            equality.name2 = f"cube{i}"
            equality.active = False
    for name in _FINGER_PADS:
        spec.geom(name).friction = list(pad_friction)
    model = spec.compile()
    if freeze_grasped_cube:
        model.eq_data[_lock_equalities(model, num_cubes), :6] = 0.0
    actuator = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, _GRIPPER_ACTUATOR)
    _stiff_finger_servo(model, actuator, _FINGER_KP)
    model.actuator_ctrlrange[actuator] = (_GRIPPER_CLOSED, _GRIPPER_MAX)
    model.actuator_forcerange[actuator, 0] = -grip_force
    slots = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_NUMERIC, "max_contact_points")
    model.numeric_data[model.numeric_adr[slots]] = (
        _CONTACT_SLOTS_BASE + _CONTACT_SLOTS_PER_CUBE * num_cubes
    )
    return model


def _lock_equalities(mj_model: mujoco.MjModel, num_cubes: int) -> np.ndarray:
    """Row of each cube's freeze equality in the model's equality tables, (num_cubes,).

    Looked up by name rather than counted from the end: the vendored scene declares an equality of
    its own, so the freeze rows are neither the first nor at a fixed offset.
    """
    return np.asarray(
        [
            mujoco.mj_name2id(
                mj_model, mujoco.mjtObj.mjOBJ_EQUALITY, _LOCK_EQUALITY.format(i)
            )
            for i in range(num_cubes)
        ],
        dtype=np.int32,
    )


def _body_name(model: Any, body: int) -> str:
    """Name of body `body`, read off the name table an `MjModel` and an `mjx.Model` share."""
    return model.names[model.name_bodyadr[body] :].split(b"\x00")[0].decode()


def _gripper_geoms(model: Any) -> tuple[int, ...]:
    """Geoms on the gripper that MuJoCo will actually collide.

    The `_GRIPPER_ROOT` subtree, minus every geom with neither a contype nor a conaffinity bit --
    those are dropped at compile time, so overlapping one costs nothing.
    """
    root = next(b for b in range(model.nbody) if _body_name(model, b) == _GRIPPER_ROOT)
    subtree = {root}
    # Bodies are numbered parents-first, so one forward pass closes the subtree.
    for body in range(root + 1, model.nbody):
        if int(model.body_parentid[body]) in subtree:
            subtree.add(body)
    return tuple(
        g
        for g in range(model.ngeom)
        if int(model.geom_bodyid[g]) in subtree
        and (int(model.geom_contype[g]) or int(model.geom_conaffinity[g]))
    )


def _geom_box(mj_model: mujoco.MjModel, geom: int) -> tuple[np.ndarray, np.ndarray]:
    """Centre and half-extents, in the geom's own frame, of a box containing geom `geom`."""
    size = mj_model.geom_size[geom]
    match mj_model.geom_type[geom]:
        case mujoco.mjtGeom.mjGEOM_BOX | mujoco.mjtGeom.mjGEOM_ELLIPSOID:
            return np.zeros(3), np.asarray(size)
        case mujoco.mjtGeom.mjGEOM_SPHERE:
            return np.zeros(3), np.full(3, size[0])
        case mujoco.mjtGeom.mjGEOM_CAPSULE:
            return np.zeros(3), np.array([size[0], size[0], size[1] + size[0]])
        case mujoco.mjtGeom.mjGEOM_CYLINDER:
            return np.zeros(3), np.array([size[0], size[0], size[1]])
        case mujoco.mjtGeom.mjGEOM_MESH:
            aabb = mj_model.mesh_aabb[mj_model.geom_dataid[geom]]
            return np.asarray(aabb[:3]), np.asarray(aabb[3:])
    raise ValueError(
        f"Gripper geom {geom} has type {mj_model.geom_type[geom]}, which _geom_box cannot bound."
        " Add its geom_size convention to the match."
    )


def _gripper_bounds(mj_model: mujoco.MjModel) -> tuple[np.ndarray, np.ndarray]:
    """Lower and upper corners, in the grasp-centre frame, of one box per gripper collision geom.

    The gripper is rigid once the fingers are placed, so these hold for every arm configuration
    and are read at `HOME_QPOS` with the fingers open as `materialise` leaves them. Bounding each
    geom separately rather than the gripper as a whole keeps the gap between the fingers free,
    which is where a cube sits when the gripper is over one.
    """
    data = mujoco.MjData(mj_model)
    data.qpos[:_NUM_ARM_JOINTS] = HOME_QPOS
    data.qpos[_NUM_ARM_JOINTS:_ARM_QPOS] = _GRIPPER_MAX
    mujoco.mj_forward(mj_model, data)
    grasp = np.asarray(compute_fk(jnp.asarray(HOME_QPOS)), dtype=np.float64)
    rotation, origin = grasp[:3, :3], grasp[:3, 3]

    corners = np.array(
        [(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=np.float64
    )
    lows, highs = [], []
    for geom in _gripper_geoms(mj_model):
        centre, half = _geom_box(mj_model, geom)
        frame = data.geom_xmat[geom].reshape(3, 3)
        local = (corners * half) @ (rotation.T @ frame).T + rotation.T @ (
            data.geom_xpos[geom] + frame @ centre - origin
        )
        lows.append(local.min(axis=0))
        highs.append(local.max(axis=0))
    return np.stack(lows), np.stack(highs)


def _hand_from_grasp(mj_model: mujoco.MjModel) -> tuple[np.ndarray, np.ndarray]:
    """The hand body's frame in the grasp-centre frame: its rotation (3, 3) and origin (3,).

    Both are bolted to the same rigid body, so this holds for every arm configuration and is read
    at `HOME_QPOS`. An equality constraint anchors in body frames, and the grasp centre is a point
    on the hand rather than a body of its own, so an offset measured there has to come back here.
    """
    data = mujoco.MjData(mj_model)
    data.qpos[:_NUM_ARM_JOINTS] = HOME_QPOS
    mujoco.mj_forward(mj_model, data)
    hand = next(
        b for b in range(mj_model.nbody) if _body_name(mj_model, b) == _GRIPPER_ROOT
    )
    grasp = np.asarray(compute_fk(jnp.asarray(HOME_QPOS)), dtype=np.float64)
    rotation = grasp[:3, :3]
    return rotation.T @ data.xmat[hand].reshape(3, 3), rotation.T @ (
        data.xpos[hand] - grasp[:3, 3]
    )


def _relative_rotation(cube: jax.Array, gripper: jax.Array) -> jax.Array:
    """The rotation carrying the gripper onto the cube, modulo the cube's symmetry, (3, 3).

    Composed on the left, so it is expressed about base axes and the rotation action that closes
    it is a scaled log map of it -- the same side `ArmController` composes on. Of the 24 images no
    camera could tell apart, the one turning through the smallest angle is taken, so a gripper
    square to the nearest face pair reads as the identity.
    """
    candidates = cube @ jnp.asarray(_CUBE_SYMMETRIES) @ gripper.T
    return candidates[jnp.argmax(jnp.trace(candidates, axis1=-2, axis2=-1))]


def _per_cube(flat: jax.Array, width: int, num_cubes: int) -> jax.Array:
    """Split the cubes' tail of a flat per-joint array into one row per cube.

    Leading batch axes are kept, so this reads the same off a single state and off a stack of them.
    The count is passed rather than inferred: `-1` would silently give one row of the arm's own
    entries when there are no cubes at all.
    """
    tail = flat[..., -width * num_cubes :] if num_cubes else flat[..., :0]
    return tail.reshape(*flat.shape[:-1], num_cubes, width)


class ResetDescriptor(eqx.Module):
    """What a reset draws and a curriculum banks.

    No `mjx.Data`: every field in one is recomputed by the next `mjx.step`, so banking them would
    multiply the bank to store what is about to be overwritten.
    """

    arm_qpos: jax.Array  # shape: (7,)
    cube_positions: jax.Array  # shape: (num_cubes, 3)
    cube_quats: jax.Array  # shape: (num_cubes, 4)
    cube_rgbs: jax.Array  # shape: (num_cubes, 3) in [0, 1]
    # Predicate instances, keyed by predicate: `.pos.pos_0` (count("pos"), 3), `.rot.rot_0`
    # (count("rot"), 3, world-frame RPY) and `.has.rgb_0` (count("has"), 3).
    pred_inst_params: tuple


class EnvState(eqx.Module):
    """What a step consumes: the simulator state, plus what the controller carries between steps."""

    data: mjx.Data
    # The pose increment applies to these, never to the pose the arm has reached: a servo lags, and
    # integrating the lag back into the command would make the same action mean a different motion
    # depending on how loaded the arm is.
    q_cmd: jax.Array  # shape: (7,)
    # Which way the gripper is currently driven, and how many steps remain before it may be
    # commanded the other way. The action requests a state rather than setting one, so a request
    # arriving during the dwell is dropped.
    gripper_closed: jax.Array  # shape: (), bool
    gripper_cooldown: jax.Array  # shape: (), int32
    # Whether the last increment could be honoured. Observed, so a policy asking for poses the arm
    # cannot take can tell that from the arm simply lagging.
    ik_ok: jax.Array  # shape: (), bool
    # Which cube the fingers have acquired, at most one. A hold is acquired by closing on a cube
    # squarely and then stands until the gripper opens or loses it, so a cube that settles deeper
    # into the fingers through a carry is still the cube being carried.
    grasp_locked: jax.Array  # shape: (num_cubes,), bool
    # Where that cube's centre was in the hand's frame when the hold was acquired, metres. Only
    # `freeze_grasped_cube` reads it, as the point the cube is pinned to.
    grasp_anchor: jax.Array  # shape: (3,)
    cube_rgbs: jax.Array  # shape: (num_cubes, 3) in [0, 1]
    pred_inst_params: tuple

    @property
    def ee_pose(self) -> jax.Array:
        """The achieved grasp-centre transform, (4, 4).

        Forward kinematics rather than `data.site_xpos`: reading a site needs the kinematics stage
        to have run, which would cost `materialise` the right to leave the pipeline unevaluated.
        """
        return compute_fk(self.arm_qpos)

    @property
    def arm_qpos(self) -> jax.Array:
        """The seven arm joint angles, radians."""
        return self.data.qpos[:_NUM_ARM_JOINTS]

    @property
    def arm_qvel(self) -> jax.Array:
        """The seven arm joint speeds, radians per second."""
        return self.data.qvel[:_NUM_ARM_JOINTS]

    @property
    def gripper_width(self) -> jax.Array:
        """Opening of one finger, metres. The second finger tracks the first by an equality."""
        return self.data.qpos[_NUM_ARM_JOINTS]

    @property
    def grip_reaction(self) -> jax.Array:
        """What the fingers are pressing against, newtons, ().

        The constraint force on the finger joint: contacts with whatever is between the fingers,
        the joint limit, and the equality that drags the second finger along. Positive when
        something resists the close.
        """
        return self.data.qfrc_constraint[_NUM_ARM_JOINTS]

    def cube_positions(self, num_cubes: int) -> jax.Array:
        return _per_cube(self.data.qpos, _FREE_JOINT_QPOS, num_cubes)[..., 0:3]

    def cube_quats(self, num_cubes: int) -> jax.Array:
        return _per_cube(self.data.qpos, _FREE_JOINT_QPOS, num_cubes)[..., 3:7]


class PartialObsFeatures(NamedTuple):
    # Achieved grasp centre: normalised position, 6D orientation, finger opening, whether the last
    # increment was honoured, which way the gripper is driven, how much dwell is left, then the
    # arm's own configuration as `[sin q, cos q]` and its joint speeds.
    arm: jax.Array  # shape: (34,)
    # Commanded grasp centre: normalised position and 6D orientation. The next action displaces
    # this, not the achieved pose, and the two differ by however far the servos lag.
    command: jax.Array  # shape: (9,)
    # The scene camera: where each cube is and what colour it is, rows in a canonical order.
    cubes: jax.Array  # shape: (num_cubes, 6) -> normalised position, rgb
    # The wrist camera on its one target: colour, offset, relative orientation, and whether it has
    # a target at all.
    detected: jax.Array  # shape: (13,)


class PrivilegedObsFeatures(NamedTuple):
    arm: jax.Array  # shape: (34,)
    command: jax.Array  # shape: (9,)
    cubes: jax.Array  # shape: (num_cubes, 6)
    detected: jax.Array  # shape: (13,)
    # Flat, in alphabet declaration order: `pos`, `rot`, then `has`, each normalised by its domain.
    flat_norm_params: jax.Array


ObsFeatures = PartialObsFeatures | PrivilegedObsFeatures


class PartialObsSpace(spaces.Struct):
    arm: spaces.Box
    command: spaces.Box
    cubes: spaces.Box
    detected: spaces.Box
    shape: "PartialObsSpace.Shape"

    class Shape(eqx.Module):
        arm: tuple[int, ...]
        command: tuple[int, ...]
        cubes: tuple[int, ...]
        detected: tuple[int, ...]

    def __init__(self, **kwargs):
        shapes = jax.tree.map(
            lambda s: s.shape, kwargs, is_leaf=lambda x: isinstance(x, spaces.Space)
        )
        self.shape = PartialObsSpace.Shape(**shapes)
        for k, v in kwargs.items():
            object.__setattr__(self, k, v)


class PrivilegedObsSpace(spaces.Struct):
    arm: spaces.Box
    command: spaces.Box
    cubes: spaces.Box
    detected: spaces.Box
    flat_norm_params: spaces.Box
    shape: "PrivilegedObsSpace.Shape"

    class Shape(eqx.Module):
        arm: tuple[int, ...]
        command: tuple[int, ...]
        cubes: tuple[int, ...]
        detected: tuple[int, ...]
        flat_norm_params: tuple[int, ...]

    def __init__(self, **kwargs):
        shapes = jax.tree.map(
            lambda s: s.shape, kwargs, is_leaf=lambda x: isinstance(x, spaces.Space)
        )
        self.shape = PrivilegedObsSpace.Shape(**shapes)
        for k, v in kwargs.items():
            object.__setattr__(self, k, v)


ObsSpace = PartialObsSpace | PrivilegedObsSpace


class FrankaCubesEnv(
    environment.Environment[
        EnvState, ResetDescriptor, EnvParams, ObsFeatures, ResetOptions, ObsSpace
    ]
):
    """A Panda commanded in Cartesian pose increments, over a floor of coloured cubes."""

    model: mjx.Model
    controller: ArmController
    # Where `materialise` gets its `Data`: the jax impl writes into one zeroed prototype, the warp
    # impl builds each world inside the vmapped reset (warp's `make_data` takes the raw `MjModel`
    # and the contact budgets). The impl not in use leaves its field None.
    _data_prototype: mjx.Data | None
    _make_data: Callable[[], mjx.Data] | None
    # The gripper's collision volume in the grasp-centre frame, one box per row.
    _gripper_low: jax.Array
    _gripper_high: jax.Array
    # The finger command that presses at `grip_force`, read back off the model that was built with
    # it so the two cannot disagree.
    _closed_ctrl: jax.Array
    # The hand body's frame in the grasp-centre frame, and the equality rows the freeze activates.
    # The rows are empty unless `freeze_grasped_cube` built them.
    _hand_rot: jax.Array
    _hand_pos: jax.Array
    _lock_eq: jax.Array
    # Which bodies each arm dof carries, for the gravity term `materialise` seeds.
    _grav_mask: jax.Array

    default_params = EnvParams(
        max_steps_in_episode=1000,
        exteroception="partial",
        num_colors=0,
        cubes_per_color=0,
        spawn_margin=0.25,
        cube_keepout=0.12,
        pos_margin=0.25,
        pos_tol=0.07,
        pos_keepout=0.18,
        rot_tol=0.3,
        rot_keepout=0.8,
        rgb_tol=0.25,
        rgb_keepout=0.7,
        grasp_radius=0.05,
        grip_force=20.0,
        gripper_dwell_steps=9,
        freeze_grasped_cube=True,
        mask_inert_gripper_action=True,
        cube_condim=6,
        cube_friction=(1.0, 0.03, 0.0001),
        pad_friction=(1.0, 0.03, 0.05),
        camera_fov_radius=0.4,
        camera_fov_angle=math.pi / 4,
        camera_setback=0.1,
        camera_blind_when_empty=False,
        observe_graspable=False,
        dt=0.05,
        sim_substeps=10,
        max_pos_step=0.02,
        max_rot_step=0.1,
        max_joint_step=0.5,
        mjx_impl="jax",
        naconmax=0,
        njmax=0,
        warp_worlds=WARP_BUDGET_WORLDS,
    )

    def __init__(self, params: EnvParams, alphabet, **kwargs):
        super().__init__(params, alphabet, **kwargs)
        num_cubes = params.num_colors * params.cubes_per_color
        mj_model = build_model(
            num_cubes,
            params.grip_force,
            params.cube_condim,
            params.cube_friction,
            params.pad_friction,
            params.freeze_grasped_cube,
        )
        expected_dt = mj_model.opt.timestep * params.sim_substeps
        if abs(expected_dt - params.dt) > _DT_TOL:
            raise ValueError(
                f"dt={params.dt} does not divide into sim_substeps={params.sim_substeps} "
                f"physics steps of {mj_model.opt.timestep}s (that is {expected_dt}s). "
                "Set dt to their product."
            )
        # Slot formulas are measured ceilings at condim 6 with headroom.
        naconmax = params.naconmax or (12 + 4 * num_cubes) * params.warp_worlds
        njmax = params.njmax or 200 + 40 * num_cubes
        self.model, self._data_prototype, self._make_data = put_model_and_data_source(
            mj_model, params.mjx_impl, naconmax, njmax
        )
        self.controller = ArmController(_REACH_LOW, _REACH_HIGH, params.max_joint_step)
        low, high = _gripper_bounds(mj_model)
        self._gripper_low = jnp.asarray(low, dtype=jnp.float32)
        self._gripper_high = jnp.asarray(high, dtype=jnp.float32)
        actuator = mujoco.mj_name2id(
            mj_model, mujoco.mjtObj.mjOBJ_ACTUATOR, _GRIPPER_ACTUATOR
        )
        self._closed_ctrl = jnp.asarray(
            mj_model.actuator_ctrlrange[actuator, 0], dtype=jnp.float32
        )
        hand_rot, hand_pos = _hand_from_grasp(mj_model)
        self._hand_rot = jnp.asarray(hand_rot, dtype=jnp.float32)
        self._hand_pos = jnp.asarray(hand_pos, dtype=jnp.float32)
        self._lock_eq = jnp.asarray(
            _lock_equalities(mj_model, num_cubes if params.freeze_grasped_cube else 0)
        )
        self._grav_mask = jnp.asarray(subtree_mask(mj_model, _NUM_ARM_JOINTS))

    @property
    def num_cubes(self) -> int:
        """How many cubes the compiled world holds.

        Read off the model rather than multiplied out of the parameters again: the model is what
        every array shape here answers to, and it is built once.
        """
        return (self.model.nq - _ARM_QPOS) // _FREE_JOINT_QPOS

    @staticmethod
    @override
    def predicate_specs(params: EnvParams) -> tuple[PredicateSpec, ...]:
        """``pos(x, y, z)``, ``rot(r, p, y)`` and ``has(r, g, b)``.

        The asymmetry in ``supply`` is the point. A target pose is a definition, so nothing bounds
        how many a task names; a held cube is an object, so the world must stock its colour.

        Every ``cap`` is 1 -- one gripper. ``pos_i & rot_j`` therefore asks the one grasp centre to
        hold position ``i`` and orientation ``j`` at once, which is why the two are drawn jointly
        rather than independently. ``has`` is capped at 1 even with several cubes per colour, since
        ``has(rgb_i)`` holds for any cube of colour ``i``.

        ``has`` is also the one *persistent* predicate: a grasped cube travels with the gripper, so
        satisfying it survives the motion that then satisfies a ``pos``/``rot`` conjunct, while a
        grasp centre is abandoned the moment the arm moves on.
        """
        pos = Domain(
            "pos",
            dim=3,
            low=_REACH_LOW,
            high=_REACH_HIGH,
            tol=params.pos_tol,
            # The floor-facing face stands off by a resting cube's centre height instead of the
            # declared fraction, so "at the cube on the floor" is a nameable target.
            margin=(
                (params.pos_margin / 2.0, params.pos_margin / 2.0),
                (params.pos_margin / 2.0, params.pos_margin / 2.0),
                (
                    (_CUBE_REST_Z - _REACH_LOW[2]) / (_REACH_HIGH[2] - _REACH_LOW[2]),
                    params.pos_margin / 2.0,
                ),
            ),
            keepout=params.pos_keepout,
        )
        rot = Domain(
            "rot",
            dim=3,
            low=-math.pi,
            high=math.pi,
            tol=params.rot_tol,
            # SO(3) is periodic: it has no faces to stand off from, and the seam at +/-pi is not a
            # wall but the same orientation reached the other way.
            margin=0.0,
            keepout=params.rot_keepout,
            metric=Metric.SO3_GEODESIC,
        )
        rgb = Domain(
            "rgb",
            dim=3,
            low=0.0,
            high=1.0,
            tol=params.rgb_tol,
            # A colour cube has no wall to stand off from: no colour is harder to reach than any
            # other, because the agent does not move through this space.
            margin=0.0,
            keepout=params.rgb_keepout,
        )
        return (
            PredicateSpec("pos", (pos,), cap=1),
            PredicateSpec("rot", (rot,), cap=1),
            PredicateSpec("has", (rgb,), cap=1, supply="num_colors", persistent=True),
        )

    @override
    def _action_space(self, params: EnvParams) -> spaces.Space:  # noqa: ARG002
        """``([dx, dy, dz, drx, dry, drz], open | close)``.

        The continuous part is a pose increment on the commanded grasp centre, scaled by
        `max_pos_step` and `max_rot_step`. The gripper is discrete because grip strength is not a
        quantity to regress: a closed gripper presses at `grip_force` whatever it meets, so the
        only decision left is which way it is driven.
        """
        return spaces.Composite(
            spaces.Box(low=-1.0, high=1.0, shape=(_ACTION_DIM,), dtype=jnp.float32),
            spaces.Discrete(n=2),
        )

    @eqx.filter_jit
    @override
    def _sample_reset(
        self,
        key: jax.Array,
        descriptor: ResetDescriptor | None,
        params: EnvParams,
        options: ResetOptions | None = None,  # noqa: ARG002
    ) -> ResetDescriptor:
        key_params, key_arm, key_palette, key_cubes, key_yaw = jax.random.split(key, 5)

        # The predicate-instance parameters are authoritative and normally arrive already sampled
        # (the curriculum draws them *before* the world so the world can be built to honour them).
        # A bare `env.reset(key)` has no sampler, so fall back to drawing them here.
        if descriptor is not None and descriptor.pred_inst_params is not None:
            pred_inst_params = descriptor.pred_inst_params
        else:
            pred_inst_params = self._sample_pred_inst_params(key_params)

        pos_domain = self.alphabet.spec("pos").args[0]
        rot_domain = self.alphabet.spec("rot").args[0]
        # Before the arm: the spawn is drawn clear of the cubes, so it has to know where they are.
        # Nothing runs the other way -- a cube is placed without reference to the arm.
        cube_positions = self._sample_cube_positions(key_cubes, pos_domain, params)
        arm_qpos = self._sample_arm_spawn(
            key_arm,
            pos_domain,
            rot_domain,
            pred_inst_params.pos.pos_0,
            pred_inst_params.rot.rot_0,
            cube_positions,
        )

        # Colours drawn per episode rather than baked into the model, and passed through when a
        # sampler has already composed them, so any per-cube perturbation it applied survives.
        if descriptor is not None and descriptor.cube_rgbs is not None:
            cube_rgbs = descriptor.cube_rgbs
        else:
            cube_rgbs = jnp.repeat(
                self._compose_palette(key_palette, params, pred_inst_params),
                params.cubes_per_color,
                axis=0,
            )

        # Upright, so every cube presents the same face to the gripper; only the yaw is free.
        yaws = jax.random.uniform(
            key_yaw, (self.num_cubes,), minval=-math.pi, maxval=math.pi
        )
        cube_quats = jnp.stack(
            [
                jnp.cos(yaws / 2),
                jnp.zeros_like(yaws),
                jnp.zeros_like(yaws),
                jnp.sin(yaws / 2),
            ],
            axis=-1,
        )
        return ResetDescriptor(
            arm_qpos=arm_qpos,
            cube_positions=cube_positions,
            cube_quats=cube_quats,
            cube_rgbs=cube_rgbs,
            pred_inst_params=pred_inst_params,
        )

    @override
    def _cheap_reset(
        self,
        key: jax.Array,
        state: EnvState,
        params: EnvParams,
        options: ResetOptions | None = None,
    ) -> EnvState:
        raise NotImplementedError("Cheap reset is not implemented for FrankaCubesEnv.")

    @override
    def select_state[T](self, pred: jax.Array, on_true: T, on_false: T) -> T:
        return mjx_select_state(pred, on_true, on_false)

    @override
    def traj_state(self, state: Any) -> Any:
        return mjx_traj_state(state)

    @override
    def materialise(self, descriptor: ResetDescriptor, params: EnvParams) -> EnvState:
        """Write the drawn arm configuration and cube poses into a `Data`, with the arm's gravity term.

        The first physics substep reads `qfrc_bias` for gravity compensation; from a zeroed `Data`
        the arm would sag for one substep on every reset, so the arm rows are seeded with the
        rest value. Every other field is recomputed by the next `mjx.step` before anything reads
        it: the observation and the propositions are derived from the joints.
        """
        cube_qpos = jnp.concatenate(
            [descriptor.cube_positions, descriptor.cube_quats], axis=-1
        ).reshape(self.num_cubes * _FREE_JOINT_QPOS)
        fingers = jnp.full((_NUM_FINGERS,), _GRIPPER_MAX, dtype=jnp.float32)
        qpos = jnp.concatenate([descriptor.arm_qpos, fingers, cube_qpos])
        # The servos hold where the arm was placed, so it does not lurch on the first step.
        ctrl = jnp.concatenate(
            [descriptor.arm_qpos, jnp.array([_GRIPPER_MAX], dtype=jnp.float32)]
        )
        proto = self._data_prototype if self._make_data is None else self._make_data()
        data = proto.replace(
            qpos=qpos,
            qvel=jnp.zeros_like(proto.qvel),
            ctrl=ctrl,
            time=jnp.zeros_like(proto.time),
        )
        gravity = rest_gravity_bias(self.model, data, self._grav_mask)
        data = data.replace(qfrc_bias=data.qfrc_bias.at[:_NUM_ARM_JOINTS].set(gravity))
        return EnvState(
            data=data,
            q_cmd=descriptor.arm_qpos,
            # Open and free to close on the first step: an episode that had to wait out a dwell
            # before its first grasp would spend it somewhere the curriculum never drew.
            gripper_closed=jnp.asarray(False),
            gripper_cooldown=jnp.asarray(0, dtype=jnp.int32),
            ik_ok=jnp.asarray(True),
            grasp_locked=jnp.zeros((self.num_cubes,), dtype=bool),
            grasp_anchor=jnp.zeros((3,), dtype=jnp.float32),
            cube_rgbs=descriptor.cube_rgbs,
            pred_inst_params=descriptor.pred_inst_params,
        )

    def _compose_palette(
        self, key: jax.Array, params: EnvParams, pred_inst_params: tuple
    ) -> jax.Array:
        """The world's ``num_colors`` cube colours, realising the ``has`` parameters.

        Sized by the world, not by the alphabet: the world always holds ``num_colors`` colours and
        the alphabet names the leading ``count("has")`` of them. Naming ``has(1, 0, 0)`` is a claim
        the world must honour, so those come straight from the parameters and the rest are drawn
        free. `supply` validation guarantees the free block is never negative.

        The curriculum composes the palette itself so it is shared across the reset fan-out; this
        only serves a sampler-less reset.
        """
        num_named = self.alphabet.count("has")
        return jnp.concatenate(
            [
                pred_inst_params.has.rgb_0,
                jax.random.uniform(key, (params.num_colors - num_named, 3)),
            ],
            axis=0,
        )

    def _clear_of_cubes(self, pose: jax.Array, cube_positions: jax.Array) -> jax.Array:
        """Whether the gripper at `pose` holds every cube outside its collision volume.

        Each cube is treated as its bounding sphere and each gripper geom as its box, so a pose
        this accepts cannot overlap; a few that would not overlap are refused with it.
        """
        local = (cube_positions - pose[:3, 3]) @ pose[:3, :3]
        gap = jnp.maximum(
            jnp.maximum(
                self._gripper_low - local[:, None, :],
                local[:, None, :] - self._gripper_high,
            ),
            0.0,
        )
        return jnp.all(jnp.linalg.norm(gap, axis=-1) >= _CUBE_BOUND_RADIUS)

    def _sample_arm_spawn(
        self,
        key: jax.Array,
        pos_domain: Domain,
        rot_domain: Domain,
        pos_targets: jax.Array,
        rot_targets: jax.Array,
        cube_positions: jax.Array,
    ) -> jax.Array:
        """Draw the seven arm joints, clear of every `pos` and `rot` target and of every cube.

        The draw is over poses rather than joints: a joint draw lands almost anywhere but inside the
        workspace box, and the box is what a target is named in.

        Clearing the `pos` targets constrains only the position and clearing the `rot` targets only
        the orientation, so each is drawn to its own acceptance; rejecting the pair jointly would
        pay the product of two independent rates for the same accept region. Reachability and cube
        clearance are the tests spanning both, so they alone redraw the pair, and the redundancy
        sweep sees only a pair that is already clear.

        Uniform RPY is not uniform on SO(3) -- it concentrates near the poles of the chart. That is
        the distribution the rest of the suite draws orientations from, so it is kept here.

        The configuration returned lies strictly inside the joint range, so no joint starts against
        a stop: reachability is tested with the wrist off its bounds, and the wrist angle is then
        refined to the usable one farthest from any bound.
        """
        target_quats = rpy_to_quat(rot_targets)
        home = jnp.asarray(HOME_QPOS)

        def propose_position(subkey: jax.Array) -> tuple[jax.Array, jax.Array]:
            position = jax.random.uniform(
                subkey,
                (3,),
                minval=jnp.asarray(pos_domain.draw_low),
                maxval=jnp.asarray(pos_domain.draw_high),
            )
            return position, jnp.all(
                pos_domain.distance(pos_targets, position) >= pos_domain.keepout
            )

        def propose_rpy(subkey: jax.Array) -> tuple[jax.Array, jax.Array]:
            rpy = jax.random.uniform(
                subkey,
                (3,),
                minval=jnp.asarray(rot_domain.low),
                maxval=jnp.asarray(rot_domain.high),
            )
            return rpy, jnp.all(
                geodesic_angle(rpy_to_quat(rpy), target_quats) >= rot_domain.keepout
            )

        def propose(subkey: jax.Array) -> tuple[tuple[jax.Array, jax.Array], jax.Array]:
            key_pos, key_rot = jax.random.split(subkey)
            position, pos_ok = _draw_until(key_pos, propose_position)
            rpy, rot_ok = _draw_until(key_rot, propose_rpy)
            pose = pose_matrix(position, rpy_to_matrix(rpy))
            solution, reachable = solve_ik_sweep(pose, home, interior=True)
            clear = self._clear_of_cubes(pose, cube_positions)
            return (solution, pose), reachable & pos_ok & rot_ok & clear

        (q, pose), ok = _draw_until(key, propose)
        # Refined once per accepted pose, outside the loop: the interior pick has positive margin
        # and stays a candidate, so the refined pick is strictly inside without a second rejection
        # loop, which under vmap would redraw every lane whenever one lane rejected.
        q = refine_wrist(pose, q[6], home)
        return eqx.error_if(
            q,
            ~ok,
            "Could not place the arm clear of every pos and rot target and every cube. Lower the"
            " spawn keepout, name fewer targets, or hold fewer cubes.",
        )

    def _sample_cube_positions(
        self, key: jax.Array, pos_domain: Domain, params: EnvParams
    ) -> jax.Array:
        """Cube centres on the floor, separated by `cube_keepout`.

        Only x and y are drawn: a cube rests on the ground plane, so its height is geometry. The
        footprint is the `pos` box inset by `spawn_margin`, which keeps cubes off the edges of the
        reachable region without tying where they rest to where a target may be named.

        Cubes are not kept clear of `pos` targets. A target over a cube is the task working -- it
        is how "put the gripper on the red cube" is expressed.
        """
        lows, highs = zip(
            *(
                inset_by_margin(
                    pos_domain.low[axis], pos_domain.high[axis], params.spawn_margin
                )
                for axis in (0, 1)
            ),
            strict=True,
        )
        footprint = Domain(
            "cube_xy",
            dim=2,
            low=lows,
            high=highs,
            tol=0.0,
            margin=0.0,
            keepout=params.cube_keepout,
        )
        xy = sample_separated_uniform(
            key, footprint, self.num_cubes, what="cube positions"
        )
        return jnp.concatenate(
            [xy, jnp.full((self.num_cubes, 1), _CUBE_REST_Z, dtype=jnp.float32)],
            axis=-1,
        )

    def _sample_pred_inst_params(self, key: jax.Array) -> tuple:
        """Draw a default set of predicate-instance parameters.

        Only for a sampler-less ``env.reset(key)``. The curriculum normally draws these itself, and
        must: `pos` and `rot` are drawn independently here, and independently drawn pairs are only
        about two thirds feasible for one end effector. The environment's own sampler solves that;
        this path is for a smoke test, where an infeasible pair costs nothing but a failed episode.
        """
        key_pos, key_rot, key_rgb = jax.random.split(key, 3)
        return self.alphabet.build_params(
            pos={
                "pos_0": sample_separated_uniform(
                    key_pos,
                    self.alphabet.spec("pos").args[0],
                    self.alphabet.count("pos"),
                    what="position targets",
                )
            },
            rot={
                "rot_0": sample_separated_uniform(
                    key_rot,
                    self.alphabet.spec("rot").args[0],
                    self.alphabet.count("rot"),
                    what="rotation targets",
                )
            },
            has={
                "rgb_0": sample_separated_uniform(
                    key_rgb,
                    self.alphabet.spec("has").args[0],
                    self.alphabet.count("has"),
                    what="cube colours",
                )
            },
        )

    @override
    def _step(
        self,
        key: jax.Array,  # noqa: ARG002
        state: EnvState,
        action: tuple[jax.Array, jax.Array],
        params: EnvParams,
    ) -> tuple[EnvState, jax.Array, jax.Array, dict[Any, Any]]:
        pose_action, grip_action = action
        pose_action = jnp.clip(pose_action, -1.0, 1.0)
        q_cmd, ik_ok = self.controller(
            state.q_cmd,
            pose_action[:3] * params.max_pos_step,
            pose_action[3:6] * params.max_rot_step,
        )

        # The discrete channel requests a gripper state; the dwell decides whether the request is
        # honoured. Without it a policy can reverse the fingers every step, which no amount of grip
        # force survives, and the observation would have to report a hand that is never anywhere.
        requested = grip_action == _GRIP_CLOSE
        flips = jnp.logical_and(
            state.gripper_cooldown == 0, requested != state.gripper_closed
        )
        gripper_closed = jnp.where(flips, requested, state.gripper_closed)
        gripper_cooldown = jnp.where(
            flips,
            params.gripper_dwell_steps,
            jnp.maximum(state.gripper_cooldown - 1, 0),
        )
        # Closing commands the far end of the finger's travel, so the servo presses at `grip_force`
        # for as long as the close is held. Opening commands the joint limit, which they can reach.
        grip_cmd = jnp.where(gripper_closed, self._closed_ctrl, _GRIPPER_MAX)
        ctrl = jnp.concatenate([q_cmd, grip_cmd[None]])

        # A hold, once acquired, stands until the gripper is opened or the fingers lose what they
        # were pressing on. Acquiring is the strict test, so a cube grasped near its rim never
        # counts; keeping is the loose one, so a carried cube settling deeper does not stop
        # counting. An existing hold wins over a fresh one, or a second cube shoved into the
        # fingers would take a hold the first still has and two cubes would read as carried.
        intact = jnp.logical_and(gripper_closed, self._grasp_intact(state, params))
        keep = jnp.logical_and(intact, state.grasp_locked)
        grasp_locked = jnp.where(
            jnp.any(keep), keep, jnp.logical_and(intact, self._graspable(state))
        )
        # Tracked while there is nothing to hold and frozen the moment there is, so the anchor is
        # where the cube sat as the hold was acquired rather than wherever it has since crept.
        grasp_anchor = jnp.where(
            jnp.any(state.grasp_locked), state.grasp_anchor, self._hand_anchor(state)
        )

        model, data = self.model, state.data
        if params.freeze_grasped_cube:
            model = model.replace(
                eq_data=model.eq_data.at[self._lock_eq, 0:3].set(grasp_anchor)
            )
            data = data.replace(
                eq_active=data.eq_active.at[self._lock_eq].set(grasp_locked)
            )

        def one_physics_step(data, _):
            # Gravity compensation on the arm's own degrees of freedom, as the real Panda's
            # position interface does. Without it the servos sag ~46 mm, most of `pos_tol`.
            # `body_gravcomp` is not a route to it: MJX ignores that field. The cubes' rows are
            # zeroed so they still fall, and the bias is one substep stale.
            gravcomp = data.qfrc_bias.at[_ARM_QVEL:].set(0.0)
            return (
                mjx.step(model, data.replace(ctrl=ctrl, qfrc_applied=gravcomp)),
                None,
            )

        data, _ = lax.scan(one_physics_step, data, None, length=params.sim_substeps)
        next_state = EnvState(
            data=data,
            q_cmd=q_cmd,
            gripper_closed=gripper_closed,
            gripper_cooldown=gripper_cooldown,
            ik_ok=ik_ok,
            grasp_locked=grasp_locked,
            grasp_anchor=grasp_anchor,
            cube_rgbs=state.cube_rgbs,
            pred_inst_params=state.pred_inst_params,
        )
        # Nothing terminates: the arm is confined to its workspace by the controller and there is
        # nothing here to fall off or collide with catastrophically.
        return (
            next_state,
            jnp.zeros((), dtype=jnp.float32),
            jnp.zeros((), dtype=bool),
            {},
        )

    @override
    def _observation_space(self, params: EnvParams) -> ObsSpace:
        arm = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(3 + _SIXD_DIM + 5 + params.observe_graspable + 3 * _NUM_ARM_JOINTS,),
            dtype=jnp.float32,
        )
        command = spaces.Box(
            low=-1.0, high=1.0, shape=(3 + _SIXD_DIM,), dtype=jnp.float32
        )
        cubes = spaces.Box(
            low=-1.0, high=1.0, shape=(self.num_cubes, 3 + 3), dtype=jnp.float32
        )
        detected = spaces.Box(
            low=-1.0, high=1.0, shape=(_DETECTED_DIM,), dtype=jnp.float32
        )
        if params.exteroception == "partial":
            return PartialObsSpace(
                arm=arm, command=command, cubes=cubes, detected=detected
            )
        elif params.exteroception == "privileged":
            return PrivilegedObsSpace(
                arm=arm,
                command=command,
                cubes=cubes,
                detected=detected,
                flat_norm_params=spaces.Box(
                    low=-1.0,
                    high=1.0,
                    shape=(self.alphabet.flat_param_size,),
                    dtype=jnp.float32,
                ),
            )
        else:
            raise ValueError(f"Unknown exteroception type: {params.exteroception}")

    @override
    def _discrete_action_mask(
        self, state: EnvState, params: EnvParams
    ) -> jax.Array | None:
        """The gripper command is live only once the dwell has elapsed.

        `step` drops a flip request while `gripper_cooldown > 0`, so the request is inert there
        and the policy must not be scored on it. `mask_inert_gripper_action` turns that off.
        """
        if not params.mask_inert_gripper_action:
            return None
        return state.gripper_cooldown == 0

    def _compute_obs(self, state: EnvState, params: EnvParams) -> ObsFeatures:
        """Proprioception, the commanded pose, a table of every cube, and the wrist camera.

        Perception is two-tiered: the table says roughly where each cube is and what colour it is,
        and the camera resolves one of them finely. Both report in the base frame, which is the
        frame the action moves the arm in and the one `pos` and `rot` are scored in.

        The achieved pose alone is not Markov: the action displaces the *commanded* pose, and the
        two differ by however far the servos lag, which nothing else reports. The dwell is reported
        for the same reason -- a gripper request the dwell will drop has to be tellable from one it
        will honour. Whether the gripper has a cube is reported outright rather than left to be
        recovered from the finger width and the mode together.
        """
        pos_domain = self.alphabet.spec("pos").args[0]
        pose = state.ee_pose
        commanded = compute_fk(state.q_cmd)
        # The same hold the labeller reads, so the observation cannot disagree with `has`.
        held = self._held(state, params)
        # -1 the moment the gripper may flip again, +1 the step it just did. A zero dwell is a
        # gripper that is always free, which is what the constant reports.
        if params.gripper_dwell_steps > 0:
            dwell_left = (
                state.gripper_cooldown / params.gripper_dwell_steps * 2.0 - 1.0
            ).astype(jnp.float32)
        else:
            dwell_left = jnp.asarray(-1.0, dtype=jnp.float32)

        # The acquisition test `_held` gates on, so the observation names the pose that would
        # carry the cube away rather than leaving it to be inferred from the close that follows.
        graspable = (
            (jnp.atleast_1d(jnp.where(jnp.any(self._graspable(state)), 1.0, -1.0)),)
            if params.observe_graspable
            else ()
        )

        arm = jnp.concatenate(
            [
                pos_domain.normalize(pose[:3, 3]),
                matrix_to_sixd(pose[:3, :3]),
                jnp.atleast_1d(state.gripper_width / _GRIPPER_MAX * 2.0 - 1.0),
                jnp.atleast_1d(jnp.where(state.ik_ok, 1.0, -1.0)),
                jnp.atleast_1d(jnp.where(state.gripper_closed, 1.0, -1.0)),
                jnp.atleast_1d(jnp.where(jnp.any(held), 1.0, -1.0)),
                *graspable,
                jnp.atleast_1d(dwell_left),
                # The joints go in as well as the pose they produce: the arm is redundant, so which
                # of the configurations reaching a pose it is in does not follow from the pose.
                jnp.sin(state.arm_qpos),
                jnp.cos(state.arm_qpos),
                state.arm_qvel / _ARM_QVEL_SCALE,
            ]
        )
        command = jnp.concatenate(
            [
                pos_domain.normalize(commanded[:3, 3]),
                matrix_to_sixd(commanded[:3, :3]),
            ]
        )
        cubes = self._scene_table(state, pos_domain)
        detected = self._detected(state, params, pose, held)

        if params.exteroception == "partial":
            return PartialObsFeatures(
                arm=arm, command=command, cubes=cubes, detected=detected
            )
        elif params.exteroception == "privileged":
            return PrivilegedObsFeatures(
                arm=arm,
                command=command,
                cubes=cubes,
                detected=detected,
                flat_norm_params=self.alphabet.flatten_params(
                    self.alphabet.normalize(state.pred_inst_params)
                ),
            )
        else:
            raise ValueError(f"Unknown exteroception type: {params.exteroception}")

    def _scene_table(self, state: EnvState, pos_domain: Domain) -> jax.Array:
        """Every cube's normalised position and colour, one row each, (num_cubes, 6).

        Rows are ordered by colour and then by position rather than by cube index. The palette
        realises the colours a task names at the leading cubes, so a fixed slot order would let a
        policy satisfy `has` without reading `rgb` at all.
        """
        rows = jnp.concatenate(
            [
                pos_domain.normalize(state.cube_positions(self.num_cubes)),
                state.cube_rgbs * 2.0 - 1.0,
            ],
            axis=-1,
        )
        # `lexsort` reads its last key as the primary one, so the precedence order is handed over
        # reversed: colour, then position breaking the tie between two cubes of one colour.
        keys = jnp.concatenate([rows[:, 3:], rows[:, :3]], axis=-1)
        return rows[jnp.lexsort(keys.T[::-1])]

    def _detected(
        self, state: EnvState, params: EnvParams, pose: jax.Array, held: jax.Array
    ) -> jax.Array:
        """What the wrist camera resolves on one cube: colour, offset, orientation, flag, (13,).

        The target is the cube `held` names, or else the nearest one in view; a held cube is
        reported whatever its bearing, since it sits inside the fingers rather than in front of
        them. The frustum is pitched `camera_setback` behind the grasp centre, while the offset
        reported through it is measured from the grasp centre. Under `camera_blind_when_empty`
        fingers shut on nothing have no target. With no target the flag is -1 and the rest is zero.
        """
        blind = jnp.concatenate([jnp.zeros(_DETECTED_DIM - 1), jnp.full(1, -1.0)])
        if self.num_cubes == 0:
            return blind

        offsets = state.cube_positions(self.num_cubes) - pose[:3, 3]
        # The approach axis in base coordinates. The frustum turns with the gripper; what the
        # camera reports through it does not.
        axis = pose[:3, :3] @ jnp.asarray(_CAMERA_AXIS)
        # Seen from behind the grasp centre, so the grasp volume sits well inside the frustum
        # rather than astride its apex.
        bearings = offsets + params.camera_setback * axis
        ranges = jnp.linalg.norm(bearings, axis=-1)
        cosines = bearings @ axis / jnp.maximum(ranges, _CAMERA_EPS)
        in_cone = jnp.logical_or(
            cosines >= jnp.cos(params.camera_fov_angle) - _CAMERA_EPS,
            ranges < _CAMERA_EPS,
        )
        in_view = jnp.logical_and(ranges <= params.camera_fov_radius, in_cone)
        # Ranked by how near the hand they are rather than the apex, so the target is the cube the
        # arm could act on soonest.
        nearest = jnp.argmin(
            jnp.where(in_view, jnp.linalg.norm(offsets, axis=-1), jnp.inf)
        )

        holding = jnp.any(held)
        target = jnp.where(holding, jnp.argmax(held), nearest)
        sees = jnp.logical_or(holding, in_view[nearest])
        if params.camera_blind_when_empty:
            # The same stall the label reads, so a grasp is never blinded and a close onto air is
            # blinded from the step the fingers stop rather than from the end of the dwell.
            closed_on_nothing = jnp.logical_and(
                state.gripper_closed, ~self._gripper_stalled(state, params)
            )
            sees = jnp.logical_and(sees, ~closed_on_nothing)

        rotation = _relative_rotation(
            quat_to_matrix(state.cube_quats(self.num_cubes)[target]), pose[:3, :3]
        )
        return jnp.where(
            sees,
            jnp.concatenate(
                [
                    state.cube_rgbs[target] * 2.0 - 1.0,
                    offsets[target] / params.camera_fov_radius,
                    matrix_to_sixd(rotation),
                    jnp.ones(1),
                ]
            ),
            blind,
        )

    def _grasp_distances(self, state: EnvState) -> jax.Array:
        """Distance from the grasp centre to each cube's centre, (num_cubes,)."""
        return jnp.linalg.norm(
            state.cube_positions(self.num_cubes) - state.ee_pose[:3, 3], axis=-1
        )

    def _grasp_offsets(self, state: EnvState) -> jax.Array:
        """Each cube's centre in the grasp-centre frame, (num_cubes, 3).

        Where the fingers hold a cube, not just how far away it is: y runs along the squeeze, x
        across the pad faces and z out along the approach.
        """
        pose = state.ee_pose
        return (state.cube_positions(self.num_cubes) - pose[:3, 3]) @ pose[:3, :3]

    def _graspable(self, state: EnvState) -> jax.Array:
        """Which cube the fingers are placed to carry away, (num_cubes,).

        The nearest cube, and only where its centre sits inside the box the pads hold through a
        carry. This is the acquisition test alone: `_held` is the hold it goes on to certify.
        """
        if self.num_cubes == 0:
            return jnp.zeros((0,), dtype=bool)
        offsets = self._grasp_offsets(state)
        inside = (
            (jnp.abs(offsets[:, 0]) <= _GRASP_FREE_TOL)
            & (jnp.abs(offsets[:, 1]) <= _GRASP_SQUEEZE_TOL)
            & (offsets[:, 2] >= _GRASP_APPROACH_LOW)
            & (offsets[:, 2] <= _GRASP_APPROACH_HIGH)
        )
        nearest = jnp.arange(self.num_cubes) == jnp.argmin(self._grasp_distances(state))
        return jnp.logical_and(inside, nearest)

    def _hand_anchor(self, state: EnvState) -> jax.Array:
        """The nearest cube's centre in the hand body's frame, (3,).

        An equality constraint anchors in body frames, and the grasp centre is a point on the hand
        rather than a body of its own.
        """
        if self.num_cubes == 0:
            return jnp.zeros((3,), dtype=jnp.float32)
        offsets = self._grasp_offsets(state)
        nearest = offsets[jnp.argmin(self._grasp_distances(state))]
        return (nearest - self._hand_pos) @ self._hand_rot

    def _grasp_intact(self, state: EnvState, params: EnvParams) -> jax.Array:
        """Which cubes the fingers could still be holding, (num_cubes,).

        What an acquired hold has to keep being true of: the fingers are pressing on something, and
        the cube is close enough to the grasp centre to be what they are pressing on.
        """
        return jnp.logical_and(
            self._gripper_stalled(state, params),
            self._grasp_distances(state) <= params.grasp_radius,
        )

    def _gripper_stalled(self, state: EnvState, params: EnvParams) -> jax.Array:
        """Whether the gripper is closed on something rather than on itself, ().

        A close is commanded to the fingers' own shut position, so closing onto nothing ends at
        rest pressing on nothing; only an object leaves the servo a standing error to saturate
        against. The fingers travel their whole stroke inside one control step, so the reaction one
        step after the command is already the settled one, and the dwell has no part in reading it.
        """
        return jnp.logical_and(
            state.gripper_closed,
            state.grip_reaction > _STALL_FORCE_FRAC * params.grip_force,
        )

    def _held(self, state: EnvState, params: EnvParams) -> jax.Array:
        """Whether each cube is being carried, (num_cubes,).

        A hold the last step acquired, and that this step can still see: `grasp_locked` names the
        cube and `_grasp_intact` says the fingers have not since lost it. At most one cube answers,
        because `grasp_locked` carries the gripper's own cap of one; nothing keeps cubes apart once
        the arm has moved them, so a per-cube test would let two satisfy `has` at once.
        """
        return jnp.logical_and(state.grasp_locked, self._grasp_intact(state, params))

    def _colour_matches(self, state: EnvState) -> jax.Array:
        """Which cubes each `has` instance's colour admits, (count("has"), num_cubes)."""
        rgb_domain = self.alphabet.spec("has").args[0]
        return (
            rgb_domain.distance(
                state.pred_inst_params.has.rgb_0[:, None, :], state.cube_rgbs[None]
            )
            <= rgb_domain.tol
        )

    def _label_distances(self, state: EnvState) -> tuple[jax.Array, jax.Array]:
        """Distance from the grasp centre to each `pos` instance, and to each `rot` instance.

        The rotation test does not go through `rot_domain.distance`: `distance` compares two domain
        values, and the arm's orientation is a rotation matrix, not an RPY triple. The guard keeps
        this from becoming a second derivation of the metric -- if the domain stops declaring the
        geodesic angle, this fails loudly rather than measuring something else.
        """
        pos_domain = self.alphabet.spec("pos").args[0]
        rot_domain = self.alphabet.spec("rot").args[0]
        if rot_domain.metric is not Metric.SO3_GEODESIC:
            raise ValueError(
                f"FrankaCubesEnv labels rotation by the geodesic angle on SO(3), but domain "
                f"{rot_domain.name!r} declares metric {rot_domain.metric}. The arm's orientation "
                "comes out of forward kinematics as a matrix, so the label cannot follow the "
                "domain's metric automatically -- change both together or neither."
            )
        pose = state.ee_pose
        pos_dists = pos_domain.distance(state.pred_inst_params.pos.pos_0, pose[:3, 3])
        rot_angles = geodesic_angle(
            matrix_to_quat(pose[:3, :3]),
            rpy_to_quat(state.pred_inst_params.rot.rot_0),
        )
        return pos_dists, rot_angles

    @override
    def compute_propositions(self, state: EnvState, params: EnvParams) -> jax.Array:
        pos_domain = self.alphabet.spec("pos").args[0]
        rot_domain = self.alphabet.spec("rot").args[0]
        pos_dists, rot_angles = self._label_distances(state)
        held = self._held(state, params)
        return self.pack_propositions(
            {
                "pos": pos_dists <= pos_domain.tol,
                "rot": rot_angles <= rot_domain.tol,
                "has": jnp.any(
                    jnp.logical_and(self._colour_matches(state), held[None, :]), axis=-1
                ),
            }
        )

    @override
    def compute_robustness(self, state: EnvState, params: EnvParams) -> jax.Array:
        pos_domain = self.alphabet.spec("pos").args[0]
        rot_domain = self.alphabet.spec("rot").args[0]
        pos_dists, rot_angles = self._label_distances(state)

        # `has(rgb)` names only a colour, so its parameter selects cubes: the margin is the approach
        # to the nearest cube of that colour, which is the one move the arm can make towards
        # carrying one. Raw negative metres, with no floor, so the gradient is monotone from across
        # the workspace down to the grasp. Shaping rescales it against its own spread, which is why
        # a unit that is not a ball radius costs nothing.
        approach = nearest_admitted_margin(
            self._grasp_distances(state)[None, :],
            self._colour_matches(state),
            0.0,
            empty=-_REACH_SPAN,
        )
        held = self._held(state, params)
        has_true = jnp.any(
            jnp.logical_and(self._colour_matches(state), held[None, :]), axis=-1
        )
        has_g = jnp.where(has_true, 1.0, jnp.minimum(approach, -_CARRY_MOAT))

        return self.pack_robustness(
            {
                "pos": tolerance_margin(pos_dists, pos_domain.tol),
                "rot": tolerance_margin(rot_angles, rot_domain.tol),
                "has": has_g,
            }
        )

    @override
    def get_renderer(
        self, params: EnvParams, **kwargs
    ) -> "BaseRenderer[ObsFeatures, ResetOptions]":
        # Imported here rather than at module scope: the renderer pulls in pygame and opens a
        # window on construction, which a training run has no use for.
        from platoltl.environments.franka_cubes_env.renderer import Renderer

        return Renderer(self, params, **kwargs)


__all__ = [
    "EnvParams",
    "EnvState",
    "FrankaCubesEnv",
    "ObsFeatures",
    "ObsSpace",
    "ResetDescriptor",
    "ResetOptions",
    "build_model",
]
