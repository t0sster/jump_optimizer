import time
import mujoco
import mujoco.viewer
import numpy as np

from robot import create_five_bar_robot


def visualize_best_candidate(best_record, sim_time=1.2):
    candidate = best_record["candidate"]
    motor = best_record["motor"]

    mjspec = create_five_bar_robot(
        x_m=candidate.x,
        L1_m=candidate.L1,
        L2_m=candidate.L2,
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

    dof_A = model.jnt_dofadr[joint_A_id]
    dof_B = model.jnt_dofadr[joint_B_id]

    qpos_A = model.jnt_qposadr[joint_A_id]
    qpos_B = model.jnt_qposadr[joint_B_id]

    qA_ref = float(data.qpos[qpos_A])
    qB_ref = float(data.qpos[qpos_B])

    dt = model.opt.timestep
    n_steps = int(sim_time / dt)

    tau_push = candidate.tau_push
    omega_limit_rad_s = candidate.omega_limit_rad_s

    prev_contact = False
    takeoff_detected = False
    landing_detected = False

    with mujoco.viewer.launch_passive(model, data) as viewer:
        for step in range(n_steps):
            t = data.time

            qA = float(data.qpos[qpos_A])
            qB = float(data.qpos[qpos_B])
            qdA = float(data.qvel[dof_A])
            qdB = float(data.qvel[dof_B])

            # Контакт стопы с землей
            contact_force = 0.0
            e_geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "E_geom")
            ground_geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "ground")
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
                    contact_force += abs(c_array[0])

            in_contact = contact_force > 1e-6

            if t < 0.15:
                tau_left = 0.0
                tau_right = 0.0
                phase = "wait"

            elif t < 0.23:
                if abs(qdA) < omega_limit_rad_s and abs(qdB) < omega_limit_rad_s:
                    tau_left = -tau_push
                    tau_right = +tau_push
                else:
                    tau_left = 0.0
                    tau_right = 0.0
                phase = "push"

            elif takeoff_detected and not landing_detected:
                kp_recover = 12.0
                kd_recover = 1.5

                tau_left = kp_recover * (qA_ref - qA) - kd_recover * qdA
                tau_right = kp_recover * (qB_ref - qB) - kd_recover * qdB

                tau_left = float(np.clip(tau_left, -0.35 * motor.rated_torque_nm, 0.35 * motor.rated_torque_nm))
                tau_right = float(np.clip(tau_right, -0.35 * motor.rated_torque_nm, 0.35 * motor.rated_torque_nm))
                phase = "recover"

            else:
                tau_left = 0.0
                tau_right = 0.0
                phase = "free"

            data.ctrl[motor_left_id] = tau_left
            data.ctrl[motor_right_id] = tau_right

            mujoco.mj_step(model, data)
            viewer.sync()
            time.sleep(dt)

            if prev_contact and not in_contact:
                takeoff_detected = True

            if takeoff_detected and (not prev_contact) and in_contact:
                landing_detected = True

            prev_contact = in_contact