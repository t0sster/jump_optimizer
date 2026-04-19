import mujoco
import numpy as np

from robot import create_five_bar_robot


def get_ground_contact_force_on_E(model, data):
    e_geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "E_geom")
    ground_geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "ground")

    total_force = 0.0
    c_array = np.zeros(6, dtype=np.float64)

    for i in range(data.ncon):
        con = data.contact[i]
        pair_match = (
            (con.geom1 == e_geom_id and con.geom2 == ground_geom_id)
            or
            (con.geom2 == e_geom_id and con.geom1 == ground_geom_id)
        )
        if pair_match:
            mujoco.mj_contactForce(model, data, i, c_array)
            total_force += abs(c_array[0])

    return total_force


def simulate_jump_once(
    x,
    L1,
    L2,
    motor,
    tau_push,
    omega_limit_rad_s,
    sim_time=1.2,
    min_jump_height=0.10,
):
    mjspec = create_five_bar_robot(
        x_m=x,
        L1_m=L1,
        L2_m=L2,
        actuator_limit_nm=motor.rated_torque_nm,
    )
    model = mjspec.compile()
    data = mujoco.MjData(model)

    data.joint("base_slider").qpos = 0.00
    mujoco.mj_forward(model, data)

    motor_left_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "motor_left")
    motor_right_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "motor_right")

    joint_A_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "joint_A_hinge")
    joint_B_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "joint_B_hinge")
    base_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base")

    dof_A = model.jnt_dofadr[joint_A_id]
    dof_B = model.jnt_dofadr[joint_B_id]

    qpos_A = model.jnt_qposadr[joint_A_id]
    qpos_B = model.jnt_qposadr[joint_B_id]

    qA_ref = float(data.qpos[qpos_A])
    qB_ref = float(data.qpos[qpos_B])

    dt = model.opt.timestep
    n_steps = int(sim_time / dt)

    energy = 0.0
    landing_force = None

    prev_contact = get_ground_contact_force_on_E(model, data) > 1e-6
    takeoff_detected = False
    landing_detected = False

    base_z_start = float(data.xpos[base_body_id][2])
    base_z_max = base_z_start

    for _ in range(n_steps):
        t = data.time

        qA = float(data.qpos[qpos_A])
        qB = float(data.qpos[qpos_B])
        qdA = float(data.qvel[dof_A])
        qdB = float(data.qvel[dof_B])

        contact_force_before = get_ground_contact_force_on_E(model, data)
        in_contact_before = contact_force_before > 1e-6

        # ---- control law ----
        if t < 0.15:
            tau_left = 0.0
            tau_right = 0.0

        elif t < 0.23:
            # Основной толчок, но ограничиваем по скорости
            if abs(qdA) < omega_limit_rad_s and abs(qdB) < omega_limit_rad_s:
                tau_left = -tau_push
                tau_right = +tau_push
            else:
                tau_left = 0.0
                tau_right = 0.0

        elif takeoff_detected and not landing_detected:
            # Возврат к стартовой конфигурации в полете
            kp_recover = 12.0
            kd_recover = 1.5

            tau_left = kp_recover * (qA_ref - qA) - kd_recover * qdA
            tau_right = kp_recover * (qB_ref - qB) - kd_recover * qdB

            tau_left = float(np.clip(tau_left, -0.35 * motor.rated_torque_nm, 0.35 * motor.rated_torque_nm))
            tau_right = float(np.clip(tau_right, -0.35 * motor.rated_torque_nm, 0.35 * motor.rated_torque_nm))

        else:
            tau_left = 0.0
            tau_right = 0.0

        data.ctrl[motor_left_id] = tau_left
        data.ctrl[motor_right_id] = tau_right

        # energy efficiency: sum(|tau * omega|) * dt
        energy += (abs(tau_left * qdA) + abs(tau_right * qdB)) * dt

        mujoco.mj_step(model, data)

        # Обновляем максимальную высоту базы
        base_z_now = float(data.xpos[base_body_id][2])
        if base_z_now > base_z_max:
            base_z_max = base_z_now

        contact_force_after = get_ground_contact_force_on_E(model, data)
        in_contact_after = contact_force_after > 1e-6

        if prev_contact and not in_contact_after:
            takeoff_detected = True

        if takeoff_detected and (not prev_contact) and in_contact_after:
            landing_detected = True
            landing_force = contact_force_after
            break

        prev_contact = in_contact_after

        if np.any(np.isnan(data.qpos)) or np.any(np.isnan(data.qvel)):
            return {
                "valid": False,
                "energy": 1e9,
                "landing_force": 1e9,
                "jump_height": 0.0,
                "takeoff_detected": False,
                "landing_detected": False,
                "meets_jump_requirement": False,
            }

    if landing_force is None:
        landing_force = 1e9

    jump_height = base_z_max - base_z_start
    meets_jump_requirement = jump_height >= min_jump_height

    valid = takeoff_detected and landing_detected and meets_jump_requirement

    return {
        "valid": valid,
        "energy": energy,
        "landing_force": landing_force,
        "jump_height": jump_height,
        "takeoff_detected": takeoff_detected,
        "landing_detected": landing_detected,
        "meets_jump_requirement": meets_jump_requirement,
    }