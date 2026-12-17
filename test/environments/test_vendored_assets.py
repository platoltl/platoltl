"""The vendored MJCF models compile, and keep the properties the MJX design assumes."""

import mujoco

from platoltl.environments.assets import GO1_SCENE, PANDA_SCENE, X2_DRONE, asset_path


def test_go1_scene_compiles():
    """Compiling resolves `meshdir` and every `<include>`, so a missing file fails here."""
    model = mujoco.MjModel.from_xml_path(str(asset_path(GO1_SCENE)))
    assert (model.nq, model.nv, model.nu) == (19, 18, 12)


def test_go1_collision_set_is_feet_and_floor():
    """Only the four feet collide, against the floor.

    Contact count drives MJX's cost, and a full self-collision Go1 is an order of magnitude
    slower. A geom-name slip in the other direction leaves nothing colliding, which
    benchmarks well and simulates nothing, so both bounds are asserted.
    """
    model = mujoco.MjModel.from_xml_path(str(asset_path(GO1_SCENE)))
    colliding = {
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i)
        for i in range(model.ngeom)
        if model.geom_contype[i] or model.geom_conaffinity[i]
    }
    assert colliding == {"floor", "FR", "FL", "RR", "RL"}


def test_go1_solver_settings_are_playground_tuned():
    """`iterations=1` holds on this MJCF's tuned armature/damping and diverges without them."""
    model = mujoco.MjModel.from_xml_path(str(asset_path(GO1_SCENE)))
    assert (model.opt.iterations, model.opt.ls_iterations) == (1, 5)
    assert model.opt.timestep == 0.004


def test_x2_compiles_with_four_thrusters():
    model = mujoco.MjModel.from_xml_path(str(asset_path(X2_DRONE)))
    assert (model.nq, model.nv, model.nu) == (7, 6, 4)


def test_x2_collides_with_nothing():
    """Every geom is non-colliding, which the drones environment depends on.

    Separation is a termination at hull radii rather than a contact, so a geom that collides
    would add contacts MJX must solve for a force the task never reads. Asserted by equality,
    not as `nconmax > 0`: here an empty collision set is the design.
    """
    model = mujoco.MjModel.from_xml_path(str(asset_path(X2_DRONE)))
    colliding = {
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i)
        for i in range(model.ngeom)
        if model.geom_contype[i] or model.geom_conaffinity[i]
    }
    assert colliding == set()


def test_panda_scene_compiles_with_seven_joints_and_a_gripper():
    model = mujoco.MjModel.from_xml_path(str(asset_path(PANDA_SCENE)))
    # Seven arm joints plus the two finger slides, which an equality constraint couples.
    assert (model.nq, model.nv, model.nu) == (9, 9, 8)


def test_panda_collision_set_is_the_hand_and_the_floor():
    """Only the parts that grasp collide.

    Mesh-mesh collision is MJX's expensive path and the arm links carry meshes, so a link
    rejoining the set costs an order of magnitude. Asserted by equality, not as `nconmax > 0`:
    a name slip in the other direction leaves nothing colliding, which benchmarks well and
    drops the cubes through the floor.
    """
    model = mujoco.MjModel.from_xml_path(str(asset_path(PANDA_SCENE)))
    colliding = {
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i)
        for i in range(model.ngeom)
        if model.geom_contype[i] or model.geom_conaffinity[i]
    }
    assert colliding == {"floor", "hand_capsule", "left_finger_pad", "right_finger_pad"}
