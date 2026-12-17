"""The Franka's alphabet, its reset draw, and what it takes to make `has` true."""

import dataclasses

import equinox as eqx
import jax
import jax.numpy as jnp
import mujoco
import numpy as np
import pytest

from platoltl.environments.environment import Environment
from platoltl.environments.franka_cubes_env import franka_cubes_env as fce
from platoltl.environments.franka_cubes_env.franka_cubes_env import FrankaCubesEnv
from platoltl.environments.franka_cubes_env.kinematics import (
    HOME_QPOS,
    Q_MAX,
    Q_MIN,
    compute_fk,
)
from platoltl.environments.predicates import Alphabet
from platoltl.environments.robustness import label_from_margin
from platoltl.utils.rotation import geodesic_angle, matrix_to_quat, rpy_to_quat
from test.conftest import declare_new_env_class_traced


def _make(counts: dict[str, int], **overrides) -> tuple[FrankaCubesEnv, fce.EnvParams]:
    """A Franka over `counts`. Each cube count is its own set of shapes, so each is a legitimately
    new env class rather than the recompile the process-wide trace budget exists to catch."""
    for method in (Environment.reset, Environment.sample_reset, Environment.step):
        declare_new_env_class_traced(method)
    params = dataclasses.replace(
        FrankaCubesEnv.default_params,
        **{"num_colors": 2, "cubes_per_color": 2, **overrides},
    )
    alphabet = Alphabet(FrankaCubesEnv.predicate_specs(params), counts)
    return FrankaCubesEnv(params, alphabet), params


def _act(pose=(0.0,) * 6, close: bool = False) -> tuple[jax.Array, jax.Array]:
    """One action: a pose increment and the gripper request.

    The gripper request is typed rather than left weak, so it traces to the same signature as one
    drawn from `jax.random.randint` and a step shared between tests is not recompiled per test.
    """
    return jnp.asarray(pose, dtype=jnp.float32), jnp.asarray(
        int(close), dtype=jnp.int32
    )


def _still(lanes: int) -> tuple[jax.Array, jax.Array]:
    """`lanes` copies of "do not move, keep the gripper open"."""
    return jnp.zeros((lanes, fce._ACTION_DIM)), jnp.zeros((lanes,), dtype=jnp.int32)


@pytest.fixture(scope="module")
def env_and_params():
    return _make({"pos": 2, "rot": 2, "has": 2})


@pytest.fixture(scope="module")
def step(env_and_params):
    """One jitted step over the shared env, for every test that drives it.

    A `filter_jit` per test is a trace per test, and the canary counting them is per process, not
    per test -- so building them separately makes the file pass or fail on which of its tests were
    selected.
    """
    env, params = env_and_params
    return eqx.filter_jit(lambda k, s, a: env.step(k, s, a, params))


def test_pos_and_rot_are_unbounded_but_has_is_stocked_by_the_world():
    """The asymmetry the environment exists to express: a pose is named, a cube is owned."""
    specs = {
        s.name: s for s in FrankaCubesEnv.predicate_specs(FrankaCubesEnv.default_params)
    }
    assert specs["pos"].supply is None
    assert specs["rot"].supply is None
    assert specs["has"].supply == "num_colors"
    # One gripper, so no two instances of any predicate can hold at once.
    assert all(s.cap == 1 for s in specs.values())


def test_a_closed_gripper_presses_at_the_grip_force_on_anything_cube_sized():
    """Grip strength is `grip_force` on an object and nothing on empty air.

    Both halves matter: a target the fingers cannot reach presses at the cap even on nothing, and a
    gain too low for the object turns the grip back into position tracking, where strength reads
    off the object's width.
    """
    grip_force = 20.0
    # The contact model is irrelevant here, so it comes from the defaults rather than being pinned
    # to values this test would then hold frozen.
    defaults = fce.FrankaCubesEnv.default_params
    model = fce.build_model(
        2,
        grip_force,
        defaults.cube_condim,
        defaults.cube_friction,
        defaults.pad_friction,
    )
    actuator = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_ACTUATOR, fce._GRIPPER_ACTUATOR
    )
    gain, bias = (
        model.actuator_gainprm[actuator, 0],
        model.actuator_biasprm[actuator, 1],
    )
    closed, joint = (
        model.actuator_ctrlrange[actuator, 0],
        model.jnt_range[fce._NUM_ARM_JOINTS],
    )
    assert bias == pytest.approx(-gain), (
        "the servo is not the position error it is derived from"
    )
    assert model.actuator_forcerange[actuator, 0] == pytest.approx(-grip_force)
    assert joint[0] <= closed <= joint[1], (
        "the close target is outside the fingers' travel, so closing onto nothing still presses"
    )
    # Saturated on anything as wide as a cube, and tapering to nothing as the fingers meet.
    assert gain * (closed - fce._CUBE_HALF[0]) <= -grip_force
    assert gain * (closed - closed) == pytest.approx(0.0)


def _contact_model():
    defaults = fce.FrankaCubesEnv.default_params
    return fce.build_model(
        1,
        defaults.grip_force,
        defaults.cube_condim,
        defaults.cube_friction,
        defaults.pad_friction,
    )


def _cube_qpos_adr(model) -> int:
    joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "cube0_free")
    return int(model.jnt_qposadr[joint])


@pytest.mark.parametrize("tilt_deg", [15.0, 30.0, 40.0, 44.0])
def test_a_cube_released_on_an_edge_falls_flat(tilt_deg):
    model = _contact_model()
    data = mujoco.MjData(model)
    data.qpos[: fce._NUM_ARM_JOINTS] = HOME_QPOS
    data.ctrl[: fce._NUM_ARM_JOINTS] = HOME_QPOS
    half, tilt = fce._CUBE_HALF[0], np.radians(tilt_deg)
    adr = _cube_qpos_adr(model)
    data.qpos[adr : adr + 3] = (0.5, 0.3, half * (np.cos(tilt) + np.sin(tilt)) + 1e-4)
    data.qpos[adr + 3 : adr + 7] = (np.cos(tilt / 2), 0.0, np.sin(tilt / 2), 0.0)
    while data.time < 1.0:
        mujoco.mj_step(model, data)
    rotation = np.zeros(9)
    mujoco.mju_quat2Mat(rotation, data.qpos[adr + 3 : adr + 7])
    upright = np.abs(rotation.reshape(3, 3)[2]).max()
    assert np.degrees(np.arccos(min(upright, 1.0))) < 1.0


def test_a_cube_between_the_pads_meets_them_with_the_pad_coefficients():
    """The pads' spin and roll reach a cube they press on, and the cube's own reach the floor."""
    defaults = fce.FrankaCubesEnv.default_params
    model = _contact_model()
    data = mujoco.MjData(model)
    data.qpos[: fce._NUM_ARM_JOINTS] = HOME_QPOS
    # Narrower than the cube, so both pads overlap it.
    data.qpos[fce._NUM_ARM_JOINTS : fce._ARM_QPOS] = 0.02
    grasp = np.asarray(compute_fk(jnp.asarray(HOME_QPOS)), dtype=np.float64)
    adr = _cube_qpos_adr(model)
    data.qpos[adr : adr + 3] = grasp[:3, 3]
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, grasp[:3, :3].ravel())
    data.qpos[adr + 3 : adr + 7] = quat
    mujoco.mj_forward(model, data)
    cube = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "cube0_geom")
    pads = {
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
        for name in fce._FINGER_PADS
    }
    touched = set()
    for contact in data.contact[: data.ncon]:
        other = {contact.geom1, contact.geom2} - {cube}
        if len(other) == 1 and other <= pads:
            touched |= other
            assert contact.dim == defaults.cube_condim
            # MuJoCo's per-contact order: two sliding, one spin, two rolling.
            slide, spin, roll = defaults.pad_friction
            assert np.allclose(contact.friction, (slide, slide, spin, roll, roll))
    assert touched == pads
    assert defaults.cube_friction[2] < fce._CUBE_HALF[0]


def test_the_contact_budget_leaves_a_grasp_room_beside_every_resting_cube():
    """Every cube can rest on the floor while the fingers hold one, with a manifold to spare.

    The budget is enforced per condim group by evicting the shallowest contacts, and all cube
    contacts share one group, so a budget that only covers the cubes at rest drops the grasp.
    """
    defaults = fce.FrankaCubesEnv.default_params
    for num_cubes in (1, 3, 6):
        model = fce.build_model(
            num_cubes,
            20.0,
            defaults.cube_condim,
            defaults.cube_friction,
            defaults.pad_friction,
        )
        slots = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_NUMERIC, "max_contact_points"
        )
        budget = model.numeric_data[model.numeric_adr[slots]]
        # Four points hold a box on a plane, four more make each fingertip's face contact.
        assert budget >= 4 * num_cubes + 8, (
            f"{num_cubes} cubes at rest plus a two-fingered grasp do not fit in {budget} slots"
        )


def test_a_task_cannot_name_more_colours_than_the_world_stocks():
    with pytest.raises(ValueError, match="num_colors"):
        _make({"pos": 1, "rot": 1, "has": 3}, num_colors=2)


def test_the_floor_facing_face_of_the_pos_box_admits_a_resting_cube():
    """A target on a cube standing on the floor must be nameable, which is why that face is
    inset by the cube's centre height and not by the declared fraction."""
    specs = {
        s.name: s for s in FrankaCubesEnv.predicate_specs(FrankaCubesEnv.default_params)
    }
    pos = specs["pos"].args[0]
    assert pos.draw_low[2] == pytest.approx(fce._CUBE_REST_Z, abs=1e-6)
    # The other five faces keep the declared margin, so the change is confined to one face.
    assert pos.draw_low[0] > pos.low[0]
    assert pos.draw_high[2] < pos.high[2]


def test_a_reset_spawns_inside_the_workspace_clear_of_every_target(env_and_params):
    env, params = env_and_params
    pos_domain = env.alphabet.spec("pos").args[0]
    rot_domain = env.alphabet.spec("rot").args[0]

    for seed in range(8):
        state, _ = env.reset(jax.random.PRNGKey(seed), None, params)
        pose = state.ee_pose
        position = np.asarray(pose[:3, 3])
        assert np.all(position >= np.asarray(pos_domain.draw_low) - 1e-3)
        assert np.all(position <= np.asarray(pos_domain.draw_high) + 1e-3)

        targets = state.pred_inst_params
        assert np.all(
            np.asarray(pos_domain.distance(targets.pos.pos_0, pose[:3, 3]))
            >= pos_domain.keepout
        )
        angles = geodesic_angle(
            matrix_to_quat(pose[:3, :3]), rpy_to_quat(targets.rot.rot_0)
        )
        assert np.all(np.asarray(angles) >= rot_domain.keepout)


def test_a_reset_never_starts_a_joint_on_its_range_bound(env_and_params):
    """A reset lies strictly inside the joint range: reachability is swept with the wrist off its
    bounds, and the pick is then refined to the usable angle farthest from any bound. A sweep
    taking its first usable grid point parks the wrist on its bound in a quarter of resets, and
    the unrefined coarse pick in a fifteenth."""
    env, params = env_and_params
    keys = jax.random.split(jax.random.PRNGKey(9), 512)
    arm_qpos = np.asarray(
        jax.vmap(lambda k: env.sample_reset(k, None, params).arm_qpos)(keys)
    )
    distance = np.minimum(arm_qpos - np.asarray(Q_MIN), np.asarray(Q_MAX) - arm_qpos)
    on_a_stop = (distance < 1e-5).any(axis=1)
    assert not on_a_stop.any(), f"{on_a_stop.sum()} of {len(keys)} resets on a stop"


@pytest.mark.slow
def test_a_reset_never_spawns_the_gripper_inside_a_cube():
    """A spawn overlapping a cube is an invalid initial state: the solver answers it with a
    violent impulse at t=0, and no reward or success metric can see that it happened.

    Batched, because only a small fraction of poses land on a cube -- a handful of seeds would
    pass against a sampler that does not test for it at all.
    """
    lanes = 128
    env, params = _make({"pos": 2, "rot": 2, "has": 2})
    keys = jax.random.split(jax.random.PRNGKey(0), lanes)
    descriptors = jax.vmap(env.sample_reset, in_axes=(0, None, None, None))(
        keys, None, params, None
    )
    states = jax.vmap(env.materialise, in_axes=(0, None))(descriptors, params)
    states, *_ = jax.vmap(env.step, in_axes=(0, 0, 0, None))(
        keys, states, _still(lanes), params
    )

    gripper = set(fce._gripper_geoms(env.model))
    cubes = {
        g
        for g in range(env.model.ngeom)
        if fce._body_name(env.model, int(env.model.geom_bodyid[g])).startswith("cube")
    }
    contact = states.data._impl.contact
    dist, geoms = np.asarray(contact.dist), np.asarray(contact.geom)
    # A slot holds a gripper-cube pair when one side is the hand or a fingertip and the other a
    # cube. Which pair lands in which slot varies per lane, so every slot has to be examined.
    penetration = np.zeros(lanes)
    for slot in range(geoms.shape[1]):
        touching = np.array(
            [
                (a in gripper and b in cubes) or (b in gripper and a in cubes)
                for a, b in geoms[:, slot]
            ]
        )
        penetration = np.maximum(
            penetration, np.where(touching & (dist[:, slot] < 0), -dist[:, slot], 0.0)
        )
    assert penetration.max() < 1e-4, (
        f"{int((penetration > 1e-4).sum())} of {lanes} resets start inside a cube,"
        f" worst {penetration.max() * 1e3:.3f} mm"
    )


def test_cubes_rest_on_the_floor_and_keep_their_distance(env_and_params):
    env, params = env_and_params
    state, _ = env.reset(jax.random.PRNGKey(0), None, params)
    positions = np.asarray(state.cube_positions(env.num_cubes))
    assert positions.shape == (params.num_colors * params.cubes_per_color, 3)
    assert np.allclose(positions[:, 2], fce._CUBE_REST_Z)

    deltas = positions[:, None, :2] - positions[None, :, :2]
    distances = np.linalg.norm(deltas, axis=-1)
    off_diagonal = ~np.eye(len(positions), dtype=bool)
    assert distances[off_diagonal].min() >= params.cube_keepout


def test_the_world_stocks_every_named_colour(env_and_params):
    """`has` is real, so naming a colour is a claim the world has to honour."""
    env, params = env_and_params
    state, _ = env.reset(jax.random.PRNGKey(1), None, params)
    rgb_domain = env.alphabet.spec("has").args[0]
    named = state.pred_inst_params.has.rgb_0
    distances = np.asarray(
        rgb_domain.distance(named[:, None, :], state.cube_rgbs[None])
    )
    assert np.all(distances.min(axis=-1) <= rgb_domain.tol)


def test_counting_has_zero_leaves_a_world_that_still_has_cubes():
    """A predicate counted 0 drops its propositions; it does not empty the world of its objects."""
    env, params = _make({"pos": 1, "rot": 1, "has": 0})
    assert env.num_cubes == params.num_colors * params.cubes_per_color
    state, obs = env.reset(jax.random.PRNGKey(0), None, params)
    assert obs.features.cubes.shape == (env.num_cubes, 6)
    assert env.compute_propositions(state, params).shape == (2,)


def test_a_world_with_no_cubes_at_all_still_steps():
    """The zero-count path on the world's side: no cubes means no free joints to slice."""
    env, params = _make({"pos": 1, "rot": 1, "has": 0}, num_colors=0, cubes_per_color=0)
    assert env.num_cubes == 0
    state, obs = env.reset(jax.random.PRNGKey(0), None, params)
    assert obs.features.cubes.shape == (0, 6)
    transition = env.step(jax.random.PRNGKey(1), state, _act(), params)
    assert not bool(transition.terminated)


def _assert_labels_agree_with_margins(env, state, params) -> set[int]:
    """`L = H(g)`, the invariant that keeps the shaping potential honest. Returns what held."""
    labels = np.asarray(env.compute_propositions(state, params))
    margins = np.asarray(env.compute_robustness(state, params))
    true_indices = set(labels[labels >= 0].tolist())
    from_margins = set(np.flatnonzero(np.asarray(label_from_margin(margins))).tolist())
    assert true_indices == from_margins
    return true_indices


def test_every_label_is_its_own_margin_thresholded(env_and_params, step):
    env, params = env_and_params
    key = jax.random.PRNGKey(3)
    state, _ = env.reset(key, None, params)
    for _ in range(12):
        key, sub, key_pose, key_grip = jax.random.split(key, 4)
        action = (
            jax.random.uniform(key_pose, (fce._ACTION_DIM,), minval=-1.0, maxval=1.0),
            jax.random.randint(key_grip, (), 0, 2),
        )
        state = step(sub, state, action).state
        _assert_labels_agree_with_margins(env, state, params)


def _scripted_pick(env, params, phases, seed: int = 0):
    """Drive the arm through `(goal | None, close, num_steps)` phases from the home pose.

    A goal maps the cube positions to a target for the grasp centre. Written against the
    *commanded* pose, not the achieved one: the action displaces the command, and driving the
    command by the achieved pose's error winds it straight through the floor. From home, whose
    orientation is the top-down grasp the vendored scene is posed in -- a drawn spawn points the
    hand anywhere on SO(3), which this script has no way to correct.
    """
    descriptor = env.sample_reset(jax.random.PRNGKey(seed), None, params)
    descriptor = eqx.tree_at(lambda d: d.arm_qpos, descriptor, jnp.asarray(HOME_QPOS))
    state = env.materialise(descriptor, params)
    step = eqx.filter_jit(lambda k, s, a: env.step(k, s, a, params))
    key = jax.random.PRNGKey(seed + 1)
    for goal, close, num_steps in phases:
        for _ in range(num_steps):
            key, sub = jax.random.split(key)
            commanded = np.asarray(compute_fk(state.q_cmd))[:3, 3]
            cubes = np.asarray(state.cube_positions(env.num_cubes))
            delta = np.zeros(3) if goal is None else goal(cubes) - commanded
            pose = np.clip(delta / params.max_pos_step, -1.0, 1.0)
            state = step(sub, state, _act((*pose, 0.0, 0.0, 0.0), close)).state
    return state


def _over_first_cube(height):
    """A goal directly above cube 0, at `height`."""
    return lambda cubes: np.array([*cubes[0, :2], height])


@pytest.mark.slow
def test_a_scripted_pick_makes_has_true():
    """Reach over a cube, descend, close, lift -- and `has` for its colour comes true."""
    env, params = _make({"pos": 1, "rot": 1, "has": 2}, num_colors=2, cubes_per_color=1)
    state = _scripted_pick(
        env,
        params,
        (
            (_over_first_cube(0.20), False, 60),
            (_over_first_cube(fce._CUBE_REST_Z), False, 60),
            (None, True, 30),
            (_over_first_cube(0.30), True, 60),
        ),
    )

    assert bool(env._gripper_stalled(state, params)), "the fingers closed on nothing"
    held = np.asarray(env._held(state, params))
    assert held[0], "the scripted pick did not end up holding the cube it was aimed at"
    # The stall is shared by every cube, so `grasp_radius` is the only thing keeping the cube on
    # the far side of the table from answering to it.
    assert not held[1], "the cube the script never went near reads as held"
    # The one state in this file where a proposition is known to hold, so the one that tests
    # `L = H(g)` on a true label rather than on a page of false ones.
    assert env.propositions.index("_has_0_") in _assert_labels_agree_with_margins(
        env, state, params
    )


@pytest.mark.slow
def test_a_second_cube_pushed_into_the_grasp_does_not_make_a_second_has_true():
    """One gripper carries one cube, however close the arm has shoved the others.

    Two true `has` instances would exceed the predicate's cap of 1, putting the assignment outside
    the set the alphabet enumerates, where `map_assignment_to_index` can only fail.
    """
    env, params = _make({"pos": 1, "rot": 1, "has": 2}, num_colors=2, cubes_per_color=1)
    state = _scripted_pick(
        env,
        params,
        (
            (_over_first_cube(0.20), False, 60),
            (_over_first_cube(fce._CUBE_REST_Z), False, 60),
            (None, True, 30),
            (_over_first_cube(0.30), True, 60),
        ),
    )
    assert np.asarray(env._held(state, params))[0], "the pick did not hold cube 0"

    # The other colour, shoved against the held cube -- inside `grasp_radius`, as an arm that has
    # been ploughing the floor for a while will manage on its own.
    beside = state.cube_positions(env.num_cubes)[0] + jnp.array([0.005, 0.0, 0.0])
    cube1 = fce._ARM_QPOS + fce._FREE_JOINT_QPOS
    qpos = state.data.qpos.at[cube1 : cube1 + 3].set(beside)
    state = eqx.tree_at(lambda s: s.data.qpos, state, qpos)

    held = np.asarray(env._held(state, params))
    assert held.sum() == 1, f"{held.sum()} cubes read as held at once"
    labels = np.asarray(env.compute_propositions(state, params))
    has_true = [
        p for p in labels[labels >= 0] if env.propositions[p].startswith("_has")
    ]
    assert len(has_true) == 1, (
        "two `has` instances hold, which the alphabet cannot represent"
    )
    env.map_assignment_to_index(labels)


@pytest.mark.slow
def test_closing_on_nothing_is_not_a_grasp():
    """The certificate is what the fingers press against, so a gripper that closes all the way
    holds nothing. Without this a `has` built on "commanded closed" would pass every test above."""
    env, params = _make({"pos": 1, "rot": 1, "has": 2}, num_colors=2, cubes_per_color=1)
    # Clear of the cube by two of its widths, so the fingers meet each other and nothing else.
    beside = lambda cubes: np.array(
        [cubes[0, 0] + 4 * fce._CUBE_HALF[0], cubes[0, 1], fce._CUBE_REST_Z]
    )
    state = _scripted_pick(
        env,
        params,
        (
            (_over_first_cube(0.20), False, 60),
            (beside, False, 60),
            (None, True, 30),
        ),
    )

    assert float(state.grip_reaction) < fce._STALL_FORCE_FRAC * params.grip_force, (
        "the gripper did not close onto nothing, so this proves nothing about the certificate"
    )
    assert not bool(env._gripper_stalled(state, params))
    assert not np.asarray(env._held(state, params)).any()
    assert env.propositions.index("_has_0_") not in _assert_labels_agree_with_margins(
        env, state, params
    )


def test_the_freeze_is_one_inactive_connect_per_cube_anchored_nowhere_in_particular():
    """What `_step` needs waiting for it in the model, and nothing when the freeze is off.

    Both anchors have to be zeroed. The compiler derives the second from the pose the model was
    compiled in, which is the cubes stacked at the origin, and leaves the first at a default a
    metre off; either would pin a grasped cube somewhere it has never been.
    """
    defaults = fce.FrankaCubesEnv.default_params
    args = (
        defaults.grip_force,
        defaults.cube_condim,
        defaults.cube_friction,
        defaults.pad_friction,
    )
    assert fce.build_model(2, *args).neq == fce.build_model(2, *args, True).neq - 2, (
        "the freeze did not add one equality per cube"
    )
    model = fce.build_model(2, *args, True)
    hand = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, fce._GRIPPER_ROOT)
    for cube, row in enumerate(fce._lock_equalities(model, 2)):
        assert model.eq_type[row] == mujoco.mjtEq.mjEQ_CONNECT
        assert model.eq_objtype[row] == mujoco.mjtObj.mjOBJ_BODY
        assert (model.eq_obj1id[row], model.eq_obj2id[row]) == (
            hand,
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"cube{cube}"),
        )
        assert not model.eq_active0[row], (
            "a cube is pinned to the hand before it is grasped"
        )
        np.testing.assert_array_equal(model.eq_data[row, :6], np.zeros(6))


@pytest.mark.slow
def test_a_frozen_cube_does_not_creep_out_of_the_fingers():
    """The freeze holds the cube where it was when the fingers closed, all through a carry.

    MuJoCo's friction is velocity-level, so a cube under a sustained load slides between pads that
    are crushing it; this is the flag that stands in for the stiction it has no model of. The test
    is the offset in the gripper's own frame rather than whether the cube was dropped: a drop is
    what the creep ends in, but the creep is the thing.
    """
    env, params = _make(
        {"pos": 1, "rot": 1, "has": 2},
        num_colors=2,
        cubes_per_color=1,
        freeze_grasped_cube=True,
    )
    grasped, carried = (
        _scripted_pick(env, params, phases)
        for phases in (
            (
                (_over_first_cube(0.20), False, 60),
                (_over_first_cube(fce._CUBE_REST_Z), False, 60),
                (None, True, 30),
            ),
            (
                (_over_first_cube(0.20), False, 60),
                (_over_first_cube(fce._CUBE_REST_Z), False, 60),
                (None, True, 30),
                (_over_first_cube(0.40), True, 120),
                (lambda _: np.array([0.35, 0.25, 0.40]), True, 120),
            ),
        )
    )

    assert np.asarray(env._held(grasped, params))[0], "the pick did not hold cube 0"
    assert np.asarray(env._held(carried, params))[0], "`has` did not survive the carry"
    offsets = [np.asarray(env._grasp_offsets(s))[0] for s in (grasped, carried)]
    assert np.linalg.norm(offsets[1] - offsets[0]) < 0.002, (
        f"the cube moved {offsets[1] - offsets[0]} m in the gripper's frame while pinned to it"
    )


def _flag(env, params, state, pose=None, held=None) -> float:
    """The wrist camera's "there is a target" flag, the last entry of `_detected`.

    `held` overrides the hold the camera is told about, which is the only way to reach the frustum
    path with a cube in the fingers: a hold bypasses it.
    """
    pose = state.ee_pose if pose is None else pose
    held = env._held(state, params) if held is None else held
    return float(env._detected(state, params, pose, held)[-1])


# Where the hold flag sits in the arm block: the pose, then the finger width, `ik_ok` and the mode.
_HELD_IN_ARM = 3 + fce._SIXD_DIM + 3


def _held_flag(env, params, state) -> float:
    return float(env.compute_obs(state, params).features.arm[_HELD_IN_ARM])


@pytest.mark.slow
def test_the_camera_keeps_the_cube_while_the_dwell_runs():
    """A close command must not blank the thing being closed on, or nothing can servo the grasp."""
    env, params = _make({"pos": 1, "rot": 1, "has": 2}, num_colors=2, cubes_per_color=1)
    state = _scripted_pick(
        env,
        params,
        (
            (_over_first_cube(0.20), False, 60),
            (_over_first_cube(fce._CUBE_REST_Z), False, 60),
            (None, True, 30),
        ),
    )
    assert np.asarray(env._held(state, params))[0], "the pick did not hold cube 0"
    assert _flag(env, params, state) == 1.0
    assert _held_flag(env, params, state) == 1.0

    # The dwell gates the gripper command and nothing else: a grasp is certified by where the
    # fingers stopped, so winding the cooldown back to full leaves the hold and the camera alone.
    locked = eqx.tree_at(
        lambda s: s.gripper_cooldown,
        state,
        jnp.asarray(params.gripper_dwell_steps, dtype=jnp.int32),
    )
    assert np.asarray(env._held(locked, params))[0]
    assert _flag(env, params, locked) == 1.0
    assert _held_flag(env, params, locked) == 1.0


@pytest.mark.slow
def test_the_frustum_admits_a_cube_the_grasp_centre_has_passed():
    """Pitched behind the grasp centre, so a cube in the fingers cannot fall out of the frustum.

    Told of no hold, since a held cube bypasses the frustum outright.
    """
    env, params = _make({"pos": 1, "rot": 1, "has": 2}, num_colors=2, cubes_per_color=1)
    state = _scripted_pick(
        env,
        params,
        (
            (_over_first_cube(0.20), False, 60),
            (_over_first_cube(fce._CUBE_REST_Z), False, 60),
            (None, True, 30),
        ),
    )
    nothing = jnp.zeros(env.num_cubes, dtype=bool)

    # Slide the grasp centre a centimetre up the approach axis, past the cube it is holding, so the
    # cube sits behind the point the offsets are measured from.
    pose = np.array(state.ee_pose)
    pose[:3, 3] += 0.01 * pose[:3, :3] @ np.asarray(fce._CAMERA_AXIS)
    pose = jnp.asarray(pose)
    behind = state.cube_positions(env.num_cubes)[0] - pose[:3, 3]
    axis = pose[:3, :3] @ jnp.asarray(fce._CAMERA_AXIS)
    assert float(behind @ axis) < 0.0, "the cube did not end up behind the grasp centre"

    assert _flag(env, params, state, pose, nothing) == 1.0
    flush = dataclasses.replace(params, camera_setback=0.0)
    assert _flag(env, flush, state, pose, nothing) == -1.0


def test_blindness_ablates_onto_the_gripper_shut_on_nothing(env_and_params):
    """`camera_blind_when_empty` costs sight only where the fingers stopped at the stall width.

    Fingers stopped on a cube keep the target from the step they stop, dwell or no dwell; only
    fingers that shut on air lose it, and they lose it as soon as they are shut.
    """
    env, params = env_and_params
    ablated = dataclasses.replace(params, camera_blind_when_empty=True)
    state, _ = env.reset(jax.random.PRNGKey(0), None, params)

    # Aim the camera at cube 0 from 5 cm back, so it is squarely inside the frustum.
    axis = np.asarray(state.ee_pose[:3, :3] @ jnp.asarray(fce._CAMERA_AXIS))
    pose = np.array(state.ee_pose)
    pose[:3, 3] = np.asarray(state.cube_positions(env.num_cubes)[0]) - 0.05 * axis
    pose = jnp.asarray(pose)

    nothing = jnp.zeros((env.num_cubes,), dtype=bool)
    first = nothing.at[0].set(True)
    # The stall reads the reaction force, so that is what a regime is posed by: nothing to press
    # against, or the cap the servo saturates at on a cube.
    on_air, on_cube = 0.0, params.grip_force

    def flag(p, closed, reaction, cooldown, held) -> float:
        regime = eqx.tree_at(
            lambda s: (s.data.qfrc_constraint, s.gripper_closed, s.gripper_cooldown),
            state,
            (
                state.data.qfrc_constraint.at[fce._NUM_ARM_JOINTS].set(reaction),
                jnp.asarray(closed),
                jnp.asarray(cooldown, dtype=jnp.int32),
            ),
        )
        return float(env._detected(regime, p, pose, held)[-1])

    dwell = params.gripper_dwell_steps
    for closed, reaction, cooldown, held in (
        (False, on_air, 0, nothing),  # open
        (
            True,
            on_cube,
            dwell,
            nothing,
        ),  # shut on a cube the camera has not been told of
        (True, on_cube, 0, first),  # carrying
    ):
        assert flag(params, closed, reaction, cooldown, held) == 1.0
        assert flag(ablated, closed, reaction, cooldown, held) == 1.0

    # Shut on air, whether or not the dwell has run out.
    for cooldown in (dwell, 0):
        assert flag(params, True, on_air, cooldown, nothing) == 1.0
        assert flag(ablated, True, on_air, cooldown, nothing) == -1.0


def test_the_dwell_drops_a_request_it_has_not_waited_out(env_and_params, step):
    """A gripper commanded to flip every step must not flip every step."""
    env, params = env_and_params
    assert params.gripper_dwell_steps > 0
    state, _ = env.reset(jax.random.PRNGKey(0), None, params)

    key = jax.random.PRNGKey(0)
    closed = []
    for i in range(3 * params.gripper_dwell_steps):
        key, sub = jax.random.split(key)
        state = step(sub, state, _act(close=i % 2 == 0)).state
        closed.append(bool(state.gripper_closed))

    # It starts open and free, so the first request lands; every later one waits out the dwell.
    flips = [i for i in range(1, len(closed)) if closed[i] != closed[i - 1]]
    assert closed[0]
    assert all(
        b - a >= params.gripper_dwell_steps
        for a, b in zip(flips, flips[1:], strict=False)
    ), f"flipped at {flips} under a dwell of {params.gripper_dwell_steps}"


def test_the_mask_and_the_dwell_reading_agree_with_the_flips(env_and_params, step):
    """A request to flip lands iff the mask is live iff the dwell reads -1.

    Flips land `gripper_dwell_steps + 1` steps apart under a request to flip on every step.
    """
    env, params = env_and_params
    state, _ = env.reset(jax.random.PRNGKey(0), None, params)

    key = jax.random.PRNGKey(4)
    flips = []
    for i in range(3 * (params.gripper_dwell_steps + 1)):
        live = bool(env._discrete_action_mask(state, params))
        dwell_left = float(
            np.asarray(env._compute_obs(state, params).arm)[_HELD_IN_ARM + 1]
        )
        key, sub = jax.random.split(key)
        nxt = step(sub, state, _act(close=not bool(state.gripper_closed))).state
        flipped = bool(nxt.gripper_closed) != bool(state.gripper_closed)
        assert flipped == live, f"step {i}: flipped={flipped}, mask live={live}"
        assert (dwell_left == pytest.approx(-1.0)) == live, (
            f"step {i}: dwell reads {dwell_left}"
        )
        if flipped:
            flips.append(i)
        state = nxt

    assert flips[0] == 0
    assert all(
        b - a == params.gripper_dwell_steps + 1
        for a, b in zip(flips, flips[1:], strict=False)
    )


def test_the_discrete_mask_is_the_dwell(env_and_params, step):
    """The policy is scored on the gripper request only where the dwell will honour it."""
    env, params = env_and_params
    state, _ = env.reset(jax.random.PRNGKey(0), None, params)
    assert bool(env.compute_obs(state, params).discrete_mask)

    key = jax.random.PRNGKey(2)
    live = []
    for _ in range(params.gripper_dwell_steps + 1):
        key, sub = jax.random.split(key)
        state = step(sub, state, _act(close=True)).state
        live.append(bool(env._discrete_action_mask(state, params)))

    # The first request lands and locks the gripper out for the whole dwell.
    assert live == [False] * params.gripper_dwell_steps + [True]

    # Ablated, the same locked-out state is scored like any other.
    unmasked = dataclasses.replace(params, mask_inert_gripper_action=False)
    locked = step(jax.random.PRNGKey(3), state, _act(close=False)).state
    assert int(locked.gripper_cooldown) > 0
    assert not bool(env.compute_obs(locked, params).discrete_mask)
    assert env.compute_obs(locked, unmasked).discrete_mask is None


def test_the_dwell_is_observable(env_and_params, step):
    """An unobservable dwell is a threshold the policy cannot see, so it goes in the observation."""
    env, params = env_and_params
    state, _ = env.reset(jax.random.PRNGKey(0), None, params)
    fresh = step(jax.random.PRNGKey(1), state, _act(close=True)).state

    assert int(fresh.gripper_cooldown) == params.gripper_dwell_steps
    arm = np.asarray(env._compute_obs(fresh, params).arm)
    assert arm.shape == env.observation_space(params).arm.shape
    # Closed, and the dwell reads full: the entries either side of the hold flag, after the pose,
    # the finger opening and `ik_ok`, and before the joints.
    assert arm[_HELD_IN_ARM - 1] == pytest.approx(1.0)
    assert arm[_HELD_IN_ARM + 1] == pytest.approx(1.0)


def test_graspable_is_observable_under_the_flag(env_and_params):
    """`observe_graspable` reports the acquisition test the labeller already runs.

    The bit is the one `_held` gates on, so a policy can tell a pose that would carry the cube away
    from one that would shut on air, without having to shut on it first. Off, the arm block is
    unchanged, so the flag is an ablation rather than a plant change.
    """
    env, params = env_and_params
    watching = dataclasses.replace(params, observe_graspable=True)
    state, _ = env.reset(jax.random.PRNGKey(0), None, params)

    assert (
        env.observation_space(watching).arm.shape[0]
        == env.observation_space(params).arm.shape[0] + 1
    )
    off = np.asarray(env._compute_obs(state, params).arm)
    assert off.shape == env.observation_space(params).arm.shape

    def bit(s) -> float:
        arm = np.asarray(env._compute_obs(s, watching).arm)
        assert arm.shape == env.observation_space(watching).arm.shape
        # Alongside the hold flag: both say what the fingers have, one before the fact.
        return float(arm[_HELD_IN_ARM + 1])

    assert not bool(np.any(env._graspable(state))), (
        "reset already sits on a graspable cube"
    )
    assert bit(state) == pytest.approx(-1.0)

    # Put cube 0 at the grasp centre, which is inside the pinch box on every axis at once.
    cube0 = fce._ARM_QPOS
    qpos = state.data.qpos.at[cube0 : cube0 + 3].set(state.ee_pose[:3, 3])
    placed = eqx.tree_at(lambda s: s.data.qpos, state, qpos)

    assert bool(np.any(env._graspable(placed))), (
        "the cube did not land inside the pinch box"
    )
    assert bit(placed) == pytest.approx(1.0)
    # The flag is the only difference: with it off that same state reports the old width.
    assert np.asarray(env._compute_obs(placed, params).arm).shape == off.shape


def test_a_fresh_reset_carries_the_arm_gravity_term(env_and_params):
    """`materialise` seeds `qfrc_bias` on the arm rows with what a forward pass would compute, so
    the first substep's gravity compensation is live and the arm does not sag on reset."""
    env, params = env_and_params
    mj_model = fce.build_model(
        env.num_cubes,
        params.grip_force,
        params.cube_condim,
        params.cube_friction,
        params.pad_friction,
        params.freeze_grasped_cube,
    )
    mj_data = mujoco.MjData(mj_model)
    for seed in range(4):
        state, _ = env.reset(jax.random.PRNGKey(seed), None, params)
        mj_data.qpos[:] = np.asarray(state.data.qpos)
        mj_data.qvel[:] = 0.0
        mujoco.mj_forward(mj_model, mj_data)
        np.testing.assert_allclose(
            np.asarray(state.data.qfrc_bias[: fce._NUM_ARM_JOINTS]),
            mj_data.qfrc_bias[: fce._NUM_ARM_JOINTS],
            atol=1e-4,
        )
