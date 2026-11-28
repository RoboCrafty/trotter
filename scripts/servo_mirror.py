"""Show the real robot's joint angles on the simulation model, live.

Reads the six servos (see servo_angles.py, which holds the calibration) and
poses the MuJoCo model the same way, hanging in the air, so you can compare
the real robot and the model side by side. The servos go limp: move the
joints by hand and watch the model follow.

    uv run mjpython scripts/servo_mirror.py
"""

import math
import time

import mujoco
import mujoco.viewer

import trotter_rl.tasks  # noqa: F401  (import first: avoids a circular import)
from servo_angles import open_port, read_angles, torque_off
from trotter_rl.robot.trotter_constants import get_spec


def main():
    spec = get_spec()
    spec.worldbody.add_light(pos=[0, 0, 3], dir=[0, 0, -1])
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[2, 2, 0.1], rgba=[0.3, 0.3, 0.35, 1])
    model = spec.compile()
    data = mujoco.MjData(model)
    data.qpos[2] = 0.45  # base in the air, upright: legs hang free
    qpos_index = {name: model.jnt_qposadr[model.joint(f"joint_{name}").id] for name in
                  ("thigh_left", "hip_left", "knee_left", "thigh_right", "hip_right", "knee_right")}

    port = open_port()
    torque_off(port)
    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            angles = read_angles(port)
            for name, angle in angles.items():
                if angle is not None:  # keep the last pose for a servo that didn't reply
                    data.qpos[qpos_index[name]] = math.radians(angle)
            mujoco.mj_kinematics(model, data)  # pose only, no physics
            viewer.sync()
            text = "  ".join(f"{n} {'--' if a is None else f'{a:+.1f}'}" for n, a in angles.items())
            print(text, end="\r", flush=True)
            time.sleep(0.02)


if __name__ == "__main__":
    main()
