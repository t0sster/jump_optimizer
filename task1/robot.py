
import mujoco
import numpy as np

def quat_from_axis_angle(axis, angle):
    axis = np.asarray(axis, dtype=float)
    axis = axis / np.linalg.norm(axis)
    s = np.sin(angle / 2.0)
    return [np.cos(angle / 2.0), axis[0] * s, axis[1] * s, axis[2] * s]


angles = np.deg2rad([135.0,
                     -105.0,
                     225.0,
                     105.0])
quat_A = quat_from_axis_angle([0, 1, 0], angles[0])
quat_C = quat_from_axis_angle([0, 1, 0], angles[1])

quat_B = quat_from_axis_angle([0, 1, 0], angles[2])
quat_D = quat_from_axis_angle([0, 1, 0], angles[3])


def planar_2r_ik(dx, dz, L1, L2, elbow_up=False):
    """
    IK для 2R-цепи в плоскости XZ.
    База в (0,0), первое звено вдоль +X при q1=0.

    dx, dz — координаты цели относительно базы сустава.
    elbow_up=False дает "обычную" неперекрещенную сборку вниз.
    """
    r2 = dx * dx + dz * dz
    r = np.sqrt(r2)
    r = np.clip(r, 1e-8, L1 + L2 - 1e-8)

    c2 = (r2 - L1 * L1 - L2 * L2) / (2.0 * L1 * L2)
    c2 = np.clip(c2, -1.0, 1.0)

    s2_abs = np.sqrt(max(0.0, 1.0 - c2 * c2))
    s2 = s2_abs if elbow_up else -s2_abs

    q2 = np.arctan2(s2, c2)
    q1 = np.arctan2(dz, dx) - np.arctan2(L2 * s2, L1 + L2 * c2)

    return q1, q2



def create_five_bar_robot(x_m, L1_m, L2_m):
    mjspec = mujoco.MjSpec()

    # Solver / physics
    mjspec.option.gravity = [0.0, 0.0, -9.81]
    mjspec.option.timestep = 0.002
    mjspec.option.iterations = 80
    mjspec.option.ls_iterations = 40
    mjspec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST

    mjspec.compiler.inertiafromgeom = True
    mjspec.compiler.autolimits = True

    world = mjspec.worldbody

    # Ground
    world.add_geom(
        name="ground",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[2.0, 2.0, 0.1],
        pos=[0, 0, 0],
        rgba=[0.5, 0.5, 0.5, 1.0],
        friction=[1.0, 0.02, 0.02]
    )
    world.add_light(pos=[0, 0, 2], dir=[0, 0, -1])

    # ---------------- BASE ----------------
    base = world.add_body(name="base", pos=[0, 0, 0.4])
    base.add_joint(
        name="base_slider",
        type=mujoco.mjtJoint.mjJNT_SLIDE,
        axis=[0, 0, 1],
        damping=0.1,
        armature=0.02,
        # range=[0.01, 5.0]
    )
    base.add_geom(
        name="base_geom",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[x_m, 0.02, 0.02],
        rgba=[0.45, 0.45, 0.45, 1.0],
        mass=0.5
    )

    # ---------------- LEFT BRANCH ----------------
    body_A = base.add_body(name="joint_A", pos=[-x_m, 0, 0])
    body_A.add_geom(
        name="A_geom",
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        size=[0.015],
        rgba=[1, 0, 0, 1],
        mass=0.02,
        contype=0,
        conaffinity=0,
    )

    link_left = body_A.add_body(name="link_L1_left", pos=[0, 0, 0], quat=quat_A)
    link_left.add_joint(
        name="joint_A_hinge",
        type=mujoco.mjtJoint.mjJNT_HINGE,
        axis=[0, 1, 0],
        range=[-45, 90],
        damping=0.1,
        armature=0.01,
    )
    link_left.add_geom(
        name="link_L1_left_geom",
        type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        fromto=[0, 0, 0, L1_m, 0, 0],
        size=[0.012],
        rgba=[0.85, 0.25, 0.25, 1.0],
        density=350
    )

    body_C = link_left.add_body(name="joint_C", pos=[L1_m, 0, 0])
    body_C.add_geom(
        name="C_geom",
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        size=[0.013],
        rgba=[1.0, 0.55, 0.1, 1.0],
        mass=0.02,
        contype=0,
        conaffinity=0,
    )

    link_left2 = body_C.add_body(name="link_L2_left", pos=[0, 0, 0], quat=quat_C)
    link_left2.add_joint(
        name="joint_C_hinge",
        type=mujoco.mjtJoint.mjJNT_HINGE,
        axis=[0, 1, 0],
        range=[30, 135],
        damping=0.1,
        armature=0.008,
    )
    link_left2.add_geom(
        name="link_L2_left_geom",
        type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        fromto=[0, 0, 0, L2_m, 0, 0],
        size=[0.011],
        rgba=[0.85, 0.55, 0.25, 1.0],
        density=320
    )

    link_left2.add_site(
        name="site_left_end",
        pos=[L2_m, 0, 0],
        size=[0.008]
    )

    # ---------------- RIGHT BRANCH ----------------
    body_B = base.add_body(name="joint_B", pos=[x_m, 0, 0])
    body_B.add_geom(
        name="B_geom",
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        size=[0.015],
        rgba=[0, 1, 0, 1],
        mass=0.02,
        contype=0,
        conaffinity=0,
    )

    link_right = body_B.add_body(name="link_L1_right", pos=[0, 0, 0], quat=quat_B)
    link_right.add_joint(
        name="joint_B_hinge",
        type=mujoco.mjtJoint.mjJNT_HINGE,
        axis=[0, 1, 0],
        range=[-90, 45],
        damping=0.1,
        armature=0.01,
    )
    link_right.add_geom(
        name="link_L1_right_geom",
        type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        fromto=[0, 0, 0, -L1_m, 0, 0],
        size=[0.012],
        rgba=[0.25, 0.85, 0.25, 1.0],
        density=350
    )

    body_D = link_right.add_body(name="joint_D", pos=[-L1_m, 0, 0])
    body_D.add_geom(
        name="D_geom",
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        size=[0.013],
        rgba=[0.55, 1.0, 0.15, 1.0],
        mass=0.02,
        contype=0,
        conaffinity=0,
    )

    link_right2 = body_D.add_body(name="link_L2_right", pos=[0, 0, 0], quat=quat_D)
    link_right2.add_joint(
        name="joint_D_hinge",
        type=mujoco.mjtJoint.mjJNT_HINGE,
        axis=[0, 1, 0],
        range=[-135, -30],
        damping=0.1,
        armature=0.008,
    )
    link_right2.add_geom(
        name="link_L2_right_geom",
        type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        fromto=[0, 0, 0, -L2_m, 0, 0],
        size=[0.011],
        rgba=[0.25, 0.85, 0.55, 1.0],
        density=320
    )
    link_right2.add_site(
        name="site_right_end",
        pos=[-L2_m, 0, 0],
        size=[0.008]
    )


    # ---------------- POINT E ----------------
    body_E = world.add_body(name="point_E", pos=[0, 0, 0.10])
    body_E.add_joint(
        name="E_slider",
        type=mujoco.mjtJoint.mjJNT_SLIDE,
        axis=[0, 0, 1],
        damping=0.1,
        armature=0.0,
    )
    body_E.add_geom(
        name="E_geom",
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        size=[0.028],
        rgba=[0.1, 0.3, 1.0, 1.0],
        mass=0.01,
        contype=1,
        conaffinity=1,
        friction=[1.2, 0.03, 0.03]
    )
    body_E.add_site(
        name="site_E_center",
        pos=[0, 0, 0],
        size=[0.008]
    )

    # ---------------- CLOSED LOOP ----------------
    mjspec.add_equality(
        name="left_to_E",
        type=mujoco.mjtEq.mjEQ_CONNECT,
        objtype=mujoco.mjtObj.mjOBJ_SITE,
        name1="site_left_end",
        name2="site_E_center",
        solref=[0.02, 1.0],
        solimp=[0.9, 0.95, 0.001, 0.5, 2.0]
    )

    mjspec.add_equality(
        name="right_to_E",
        type=mujoco.mjtEq.mjEQ_CONNECT,
        objtype=mujoco.mjtObj.mjOBJ_SITE,
        name1="site_right_end",
        name2="site_E_center",
        solref=[0.02, 1.0],
        solimp=[0.9, 0.95, 0.001, 0.5, 2.0]
    )

    # ---------------- ACTUATORS ----------------
    mjspec.add_actuator(
        name="motor_left",
        trntype=mujoco.mjtTrn.mjTRN_JOINT,
        target="joint_A_hinge",
        gaintype=mujoco.mjtGain.mjGAIN_FIXED,
        gainprm=[1.0] + [0.0] * 9,
        biastype=mujoco.mjtBias.mjBIAS_NONE,
        biasprm=[0.0] * 10,
        gear=[1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ctrllimited=True,
        ctrlrange=[-50.0, 50.0]
    )

    mjspec.add_actuator(
        name="motor_right",
        trntype=mujoco.mjtTrn.mjTRN_JOINT,
        target="joint_B_hinge",
        gaintype=mujoco.mjtGain.mjGAIN_FIXED,
        gainprm=[1.0] + [0.0] * 9,
        biastype=mujoco.mjtBias.mjBIAS_NONE,
        biasprm=[0.0] * 10,
        gear=[1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ctrllimited=True,
        ctrlrange=[-50.0, 50.0]
    )

    # ---------------- SENSORS ----------------
    mjspec.add_sensor(
        name="E_pos",
        type=mujoco.mjtSensor.mjSENS_FRAMEPOS,
        objtype=mujoco.mjtObj.mjOBJ_SITE,
        objname="site_E_center"
    )
    mjspec.add_sensor(
        name="base_pos",
        type=mujoco.mjtSensor.mjSENS_FRAMEPOS,
        objtype=mujoco.mjtObj.mjOBJ_BODY,
        objname="base"
    )

    return mjspec