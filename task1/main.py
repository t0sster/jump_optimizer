import time
import mujoco
import mujoco.viewer
import numpy as np

from jump import *
from robot import *


def main():
    x = 0.12
    L1 = 0.25
    L2 = 0.25

    mjspec = create_five_bar_robot(x, L1, L2)
    model = mjspec.compile()
    data = mujoco.MjData(model)

    data.joint("base_slider").qpos = 0.00
    data.joint("E_slider").qpos = -0.12

    mujoco.mj_forward(model, data)


    with mujoco.viewer.launch_passive(model, data) as viewer:
        energy, max_contact = run_jump_cycle(model, data, viewer)

    print(f"\nTotal energy = {energy:.6f}")
    print(f"Max contact  = {max_contact:.6f}")

    # mujoco.viewer.launch(model, data)


if __name__ == "__main__":
    main()