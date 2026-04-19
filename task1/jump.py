import mujoco
import numpy as np
import time

def get_ground_contact_force_on_E(model, data):
    e_geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "E_geom")
    ground_geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "ground")

    total_force = 0.0
    c_array = np.zeros(6, dtype=np.float64)

    for i in range(data.ncon):
        con = data.contact[i]
        pair_match = (
            (con.geom1 == e_geom_id and con.geom2 == ground_geom_id) or
            (con.geom2 == e_geom_id and con.geom1 == ground_geom_id)
        )
        if pair_match:
            mujoco.mj_contactForce(model, data, i, c_array)
            total_force += abs(c_array[0])

    return total_force


def run_jump_cycle(model, data, viewer):
    motor_left_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "motor_left")
    motor_right_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "motor_right")

    joint_A_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "joint_A_hinge")
    joint_B_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "joint_B_hinge")

    dof_A = model.jnt_dofadr[joint_A_id]
    dof_B = model.jnt_dofadr[joint_B_id]

    dt = model.opt.timestep
    t = 0.0
    step = 0

    energy = 0.0
    max_contact = 0.0

    tau_push = 26.0

    while viewer.is_running():
        qdA = float(data.qvel[dof_A])
        qdB = float(data.qvel[dof_B])
        ground_contact = get_ground_contact_force_on_E(model, data)

        if t < 0.5:
            tau_left = 0.0
            tau_right = 0.0

        elif t < 0.55:
            tau_left = -tau_push
            tau_right = +tau_push

        else:
            tau_left, tau_right = 0, 0

        data.ctrl[motor_left_id] = tau_left
        data.ctrl[motor_right_id] = tau_right

        energy += (abs(tau_left * qdA) + abs(tau_right * qdB)) * dt
        max_contact = max(max_contact, ground_contact)

        mujoco.mj_step(model, data)
        viewer.sync()
        time.sleep(dt)

        # if step % 100 == 0:
        #     e_pos = data.sensor("E_pos").data.copy()
        #     base_pos = data.sensor("base_pos").data.copy()
        #     print(
        #         f"t={t:.3f}  phase={phase:<7}  "
        #         f"base_z={base_pos[2]:.3f}  E_z={e_pos[2]:.3f}  "
        #         f"contact={ground_contact:.3f}  vz={base_vz:.3f}  "
        #     )

        t += dt
        step += 1

    return energy, max_contact

