"""Replay a real servo log in the simulation and compare, joint by joint.

The real side: hang the robot by its base (legs free in the air), run sine
waves with scripts/servo_web.py; each run is logged to a CSV (commanded and
measured angles of all six joints). This script sends the same commands, at
the same times, to the simulated robot hanging the same way, once per servo
model, and plots commanded / real / simulated angle for every joint:

    uv run python scripts/actuator_replay.py sine_2026-11-28_15-00-00.csv
    uv run python scripts/actuator_replay.py log.csv --models current m1 m6 --kp 16

Models: "current" = the servo model training uses now (trotter_constants),
"m1".."m6" = BAM's identified STS3215 models (Rhoban's better-actuator-models,
measured on the 1:345 C001 at 7.4 V), "scaled" = m6 scaled to our gear
ratios (src/trotter_rl/robot/bam_params: C044 1:191, C046 1:147). --kp is the servos' firmware P gain
(the BAM models need it; check yours with servo_angles.py).

Prints, per joint and model, the RMS error to the real angle and the
amplitude ratio and lag of the motion (all relative to the command), and
saves the plot next to the log as <log>_replay.png.
"""

import argparse
import csv
import os

import numpy as np

import trotter_rl.tasks  # noqa: F401  (import first: avoids a circular import)
import matplotlib

matplotlib.use("Agg")  # render to a file, no window
import matplotlib.pyplot as plt
import torch
from bam.mjlab import BamActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.scene import Scene, SceneCfg
from mjlab.sim import MujocoCfg, Simulation, SimulationCfg

from trotter_rl.robot.trotter_constants import TROTTER_ARTICULATION, get_spec

JOINTS = ("thigh_left", "hip_left", "knee_left", "thigh_right", "hip_right", "knee_right")
DT = 0.005  # physics step [s], the same as training
PARAMS_DIR = os.path.join(os.path.dirname(__file__), "..", "src", "trotter_rl", "robot", "bam_params")
COLORS = {"current": "#e8a33d", "m1": "#4a90d9", "m6": "#2ca05a", "scaled": "#c0392b"}


def load_log(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    t_cmd = np.array([float(r["t_cmd"]) for r in rows])
    t_read = np.array([float(r["t_read"]) for r in rows])
    cmd = np.radians([[float(r[f"cmd_{j}"]) for j in JOINTS] for r in rows])
    meas = np.radians([[float(r[f"meas_{j}"]) if r[f"meas_{j}"] else np.nan for j in JOINTS] for r in rows])
    return t_cmd, t_read, cmd, meas


def hanging_spec():
    """Trotter with its base welded in the air: no free joint, legs hang free."""
    spec = get_spec()
    spec.delete(spec.joint("base_link_freejoint"))
    spec.body("base_link").pos = [0.0, 0.0, 0.6]
    # No collisions: the legs swing in the air. Also needed because welding the
    # base to the world switches off MuJoCo's "parent and child body don't
    # collide" rule, and the hip parts (children of the base) overlap it.
    for geom in spec.geoms:
        geom.contype = geom.conaffinity = 0
    return spec


def simulate(model, kp, t_cmd, cmd, start_pos):
    """Joint angles [rad] of the simulated robot at every physics step."""
    if model == "current":
        articulation = TROTTER_ARTICULATION
    elif model == "scaled":  # BAM m6 scaled to each servo's gear ratio (C044 1:191, C046 1:147)
        groups = {"c044": ("joint_thigh_left", "joint_hip_left", "joint_thigh_right", "joint_hip_right"),
                  "c046": ("joint_knee_left", "joint_knee_right")}
        actuators = tuple(
            BamActuatorCfg(json_path=os.path.join(PARAMS_DIR, f"sts3215_{g}_m6.json"),
                           target_names_expr=names, kp_fw=float(kp))
            for g, names in groups.items())
        articulation = EntityArticulationInfoCfg(actuators=actuators)
    else:
        bam = BamActuatorCfg(motor_name="feetech_sts3215_7_4V", model=model,
                             target_names_expr=("joint_.*",), kp_fw=float(kp))
        articulation = EntityArticulationInfoCfg(actuators=(bam,))
    entity_cfg = EntityCfg(
        spec_fn=hanging_spec,
        articulation=articulation,
        init_state=EntityCfg.InitialStateCfg(
            joint_pos={f"joint_{j}": float(q) for j, q in zip(JOINTS, start_pos)}, joint_vel={".*": 0.0}),
    )
    scene = Scene(SceneCfg(num_envs=1, terrain=None, entities={"robot": entity_cfg}), "cpu")
    sim = Simulation(num_envs=1, cfg=SimulationCfg(mujoco=MujocoCfg(timestep=DT)),
                     model=scene.compile(), device="cpu")
    scene.initialize(sim.mj_model, sim.model, sim.data)
    # BAM writes friction per robot into these model fields: they must be per-world.
    sim.expand_model_fields(("dof_frictionloss", "dof_damping"))
    robot = scene["robot"]
    order = [robot.joint_names.index(f"joint_{j}") for j in JOINTS]  # log order -> sim order

    sim.reset()
    scene.reset()
    q0 = torch.zeros(1, len(JOINTS))
    q0[0, order] = torch.tensor(start_pos, dtype=torch.float32)
    robot.write_joint_state_to_sim(q0, torch.zeros_like(q0))
    sim.forward()

    times = np.arange(0.0, t_cmd[-1] + 0.2, DT)
    angles = np.zeros((len(times), len(JOINTS)))
    for k, t in enumerate(times):
        angles[k] = robot.data.joint_pos[0, order].numpy()
        i = max(np.searchsorted(t_cmd, t, side="right") - 1, 0)  # latest command sent by time t
        target = torch.zeros(1, len(JOINTS))
        target[0, order] = torch.tensor(cmd[i], dtype=torch.float32)
        robot.set_joint_position_target(target)
        scene.write_data_to_sim()
        sim.step()
        scene.update(dt=DT)
    return times, angles


def amplitude_and_lag(t, cmd, q):
    """How big the motion is relative to the command, and how late [ms]."""
    c, x = cmd - cmd.mean(), q - np.nanmean(q)
    ok = ~np.isnan(x)
    ratio = np.std(x[ok]) / max(np.std(c[ok]), 1e-9)
    dt = np.median(np.diff(t))
    shifts = range(0, int(0.3 / dt))  # search lags up to 300 ms
    errors = [np.nanmean((x[s:] - c[: len(c) - s] * ratio) ** 2) for s in shifts]
    return ratio, shifts[int(np.argmin(errors))] * dt * 1000


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("log", help="CSV from servo_web.py (~/servo_logs/sine_*.csv)")
    parser.add_argument("--models", nargs="+", default=["current", "m1", "m6"])
    parser.add_argument("--kp", type=int, default=32, help="servo firmware P gain (BAM models)")
    args = parser.parse_args()

    t_cmd, t_read, cmd, meas = load_log(args.log)
    start = np.where(np.isnan(meas[0]), cmd[0], meas[0])
    sims = {m: simulate(m, args.kp, t_cmd, cmd, start) for m in args.models}

    fig, axes = plt.subplots(len(JOINTS), 1, figsize=(12, 2.2 * len(JOINTS)), sharex=True)
    print(f"{'joint':12s} {'source':8s} {'RMS err to real':>16s} {'amplitude':>10s} {'lag':>8s}")
    for j, (name, ax) in enumerate(zip(JOINTS, axes)):
        ax.plot(t_cmd, np.degrees(cmd[:, j]), color="#999", ls="--", lw=1, label="command")
        ax.plot(t_read, np.degrees(meas[:, j]), color="black", lw=1.6, label="real")
        ratio, lag = amplitude_and_lag(t_read, cmd[:, j], meas[:, j])
        print(f"{name:12s} {'real':8s} {'':>16s} {ratio:>9.2f}x {lag:>6.0f}ms")
        for model, (times, angles) in sims.items():
            q = np.interp(t_read, times, angles[:, j])  # sim angle at the real read times
            ax.plot(t_read, np.degrees(q), color=COLORS.get(model, None), lw=1.2, label=f"sim {model}")
            rms = np.degrees(np.sqrt(np.nanmean((q - meas[:, j]) ** 2)))
            ratio, lag = amplitude_and_lag(t_read, cmd[:, j], q)
            print(f"{'':12s} {model:8s} {rms:>13.1f} deg {ratio:>9.2f}x {lag:>6.0f}ms")
        ax.set_ylabel(f"{name}\n[deg]")
    axes[0].legend(loc="upper right", ncol=2 + len(sims), fontsize=8)
    axes[-1].set_xlabel("time [s]")
    fig.suptitle(f"{os.path.basename(args.log)}  (BAM kp = {args.kp})")
    fig.tight_layout()
    out = os.path.splitext(args.log)[0] + "_replay.png"
    fig.savefig(out, dpi=110)
    print("Plot:", out)


if __name__ == "__main__":
    main()
