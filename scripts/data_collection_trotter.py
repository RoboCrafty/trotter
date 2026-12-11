"""Chirp data collection on the real Trotter, for PACE actuator identification.

Adapted from pace-sim2real/scripts/pace/data_collection.py: the RobotInterface
is filled in with the same servo code servo_web.py uses (servo_angles.py:
Feetech STS3215 protocol, ESP32 bridge or USB driver). Run it on the Pi (or the
Mac with the driver plugged in), with the robot HUNG BY ITS BASE, legs free:

    python3 scripts/data_collection_trotter.py --dry-run     # read the pose, print the plan, move nothing
    python3 scripts/data_collection_trotter.py               # asks for "go", then runs

What it does (all six joints at once, like PACE does):
  1. Reads the six joint angles and takes that pose as the chirp CENTER.
  2. Torque on, holding the pose (same no-jump procedure as servo_web.py).
  3. For --duration seconds sends  center + env(t) * amplitude * sin(chirp(t))
     to all six joints at --rate Hz (sync write, no speed or accel limit, like
     servo_web's sine), and reads the six angles before every command.
     The chirp sweeps linearly from --min_frequency to --max_frequency; the
     envelope ramps the amplitude up and down over 0.5 s, so the run starts
     and ends exactly at the center pose.
  4. Back at the center, torque off (legs go limp).
  Ctrl+C at any time: sends the center pose and switches torque off.

Output: chirp_data.npz (and chirp_data.pt if torch is installed, the format
pace-sim2real's fit.py reads) with time (T,), dof_pos (T,6) measured and
des_dof_pos (T,6) commanded, in RADIANS, in the simulation's joint convention
(servo_angles.py does the conversion), columns in JOINT_NAMES order. Copy it to
pace-sim2real/data/trotter/chirp_data.pt and fit with
    --joints joint_thigh_left joint_hip_left ...   (the order printed at the end).
Use the firmware P gain printed at the start as fit.py's --kp (scaled to the
simulation's units).
"""

import argparse
import os
import sys
import time

import numpy as np

from servo_angles import JOINTS, TORQUE_ENABLE, open_port, read_angles, read_reply, send, torque_off, write_reg

# Same ranges as servo_web.py's sliders [deg]: the simulation's joint limits (thighs have none).
LIMITS = {"thigh": (-180.0, 180.0), "hip": (-50.0, 50.0), "knee": (-112.5, 67.5)}
GOAL_POSITION, ACCEL_REG, P_GAIN_REG = 42, 41, 21  # register addresses
HOLD = {"accel": 20, "speed": 300}  # gentle motion for taking hold (servo_web's "slow")
FADE = 0.5  # s, amplitude ramp at the start and end of the chirp
JOINT_NAMES = [f"joint_{n}" for n in JOINTS]  # simulation joint names, data column order


class RobotInterface:
    """The six servos, in JOINTS order. Angles in DEGREES here (servo_web's convention)."""

    def __init__(self):
        self.port = open_port()
        self.names = list(JOINTS)

    # -- helpers copied from servo_web.py (it can't be imported: it starts a web server) --
    def _count(self, name, angle):
        joint = JOINTS[name]
        lo, hi = LIMITS[name.split("_")[0]]
        angle = min(max(angle, lo), hi)
        count = round(2048 + joint["sign"] * (angle - joint["ref"]) * 4096 / 360)
        return min(max(count, 0), 4095)

    def read_joint_positions(self):
        """Measured angles [deg], shape (6,); NaN for a servo that didn't answer."""
        angles = read_angles(self.port)
        return np.array([np.nan if angles[n] is None else angles[n] for n in self.names])

    def send_joint_targets(self, target_deg):
        """All six goals at once: one sync-write packet, no speed limit, no reply."""
        params = [GOAL_POSITION, 6]
        for name, angle in zip(self.names, target_deg):
            count = self._count(name, angle)
            params += [JOINTS[name]["id"], count & 0xFF, count >> 8, 0, 0, 0, 0]
        send(self.port, 0xFE, 0x83, params)

    def firmware_p_gains(self):
        gains = {}
        for name in self.names:
            self.port.reset_input_buffer()
            send(self.port, JOINTS[name]["id"], 0x02, [P_GAIN_REG, 1])
            data = read_reply(self.port)
            gains[name] = None if data is None or len(data) != 1 else data[0]
        return gains

    def start(self, hold_deg):
        """Hold the given pose (the current one) slowly and switch torque on: no jump."""
        for name, angle in zip(self.names, hold_deg):
            sid, count = JOINTS[name]["id"], self._count(name, angle)
            write_reg(self.port, sid, ACCEL_REG, HOLD["accel"])
            send(self.port, sid, 0x03, [GOAL_POSITION, count & 0xFF, count >> 8, 0, 0,
                                        HOLD["speed"] & 0xFF, HOLD["speed"] >> 8])
            read_reply(self.port)
            write_reg(self.port, sid, TORQUE_ENABLE, 1)
        for name in self.names:  # chirp with no acceleration limit, like servo_web's sine
            write_reg(self.port, JOINTS[name]["id"], ACCEL_REG, 0)

    def stop(self, center_deg=None):
        """Back to the center pose, then torque off (limp)."""
        try:
            if center_deg is not None:
                self.send_joint_targets(center_deg)
                time.sleep(0.5)
            for name in self.names:
                write_reg(self.port, JOINTS[name]["id"], ACCEL_REG, HOLD["accel"])
        finally:
            torque_off(self.port)


def chirp_trajectory(center, amplitude, duration, rate, min_frequency, max_frequency):
    """Linear chirp around ``center`` (6,): time (T,) and targets (T, 6), same unit as center/amplitude."""
    t = np.arange(int(duration * rate)) / rate
    f0, f1 = min_frequency, max_frequency
    phase = 2 * np.pi * (f0 * t + ((f1 - f0) / (2 * duration)) * t**2)
    envelope = np.clip(np.minimum(t, duration - t) / FADE, 0.0, 1.0)  # starts and ends at the center
    return t, center[None, :] + amplitude * (envelope * np.sin(phase))[:, None]


def check_limits(names, center, amplitude):
    problems = []
    for name, c in zip(names, center):
        lo, hi = LIMITS[name.split("_")[0]]
        if c - amplitude < lo or c + amplitude > hi:
            problems.append(f"{name}: {c - amplitude:+.1f}..{c + amplitude:+.1f} deg leaves the limits {lo}..{hi}")
    return problems


def print_plan(robot, center, args):
    amp = np.degrees(args.amplitude)
    print(f"\nChirp {args.min_frequency}-{args.max_frequency} Hz, {args.duration:.0f} s, {args.rate:.0f} Hz, "
          f"amplitude +-{amp:.1f} deg on ALL joints at the same time.")
    print(f"Peak target speed {args.amplitude * 2 * np.pi * args.max_frequency:.1f} rad/s at the end "
          "(faster than the servos can follow: they will lag and shrink, that is what is being measured).\n")
    print(f"{'joint':12s} {'ID':>3s} {'center':>9s} {'moves between':>22s}  limits")
    for name, c in zip(robot.names, center):
        lo, hi = LIMITS[name.split("_")[0]]
        print(f"{name:12s} {JOINTS[name]['id']:>3d} {c:>+8.1f}° {c - amp:>+9.1f}° ..{c + amp:>+8.1f}°  {lo}..{hi}")
    print("\nLeft/right hips: the same sign swings both legs to the same side (left + is outward, right - is outward).")


def record_real(robot, targets_deg, rate):
    """Play the targets at ``rate`` Hz, reading the angles before each command. Returns (deg, actual times)."""
    n = targets_deg.shape[0]
    measured = np.full_like(targets_deg, np.nan)
    t_actual = np.zeros(n)
    misses = np.zeros(len(robot.names), dtype=int)  # consecutive missing replies per joint
    t_start = time.perf_counter()
    for k in range(n):
        wait = t_start + k / rate - time.perf_counter()
        if wait > 0:
            time.sleep(wait * 0.9)
        while time.perf_counter() < t_start + k / rate:
            pass  # busy-wait for accurate timing
        t_actual[k] = time.perf_counter() - t_start
        reading = robot.read_joint_positions()
        missing = np.isnan(reading)
        misses = np.where(missing, misses + 1, 0)
        if misses.max() >= 10:
            raise RuntimeError(f"servo {robot.names[int(misses.argmax())]} stopped answering")
        if missing.any() and k > 0:
            reading = np.where(missing, measured[k - 1], reading)  # hold the last value
        measured[k] = reading
        robot.send_joint_targets(targets_deg[k])
        if k % int(rate) == 0:
            print(f"[INFO]: {k / rate:.1f} / {n / rate:.1f} s", end="\r", flush=True)
    print()
    return measured, t_actual


def main():
    parser = argparse.ArgumentParser(description="Chirp data collection for PACE on the real Trotter.")
    parser.add_argument("--rate", type=float, default=100.0, help="Control/recording rate in Hz (servo_web's sine uses 100).")
    parser.add_argument("--min_frequency", type=float, default=0.1, help="Chirp start frequency in Hz.")
    parser.add_argument("--max_frequency", type=float, default=10.0, help="Chirp end frequency in Hz.")
    parser.add_argument("--duration", type=float, default=20.0, help="Chirp duration in seconds.")
    parser.add_argument("--amplitude", type=float, default=0.2, help="Chirp amplitude in rad (all joints).")
    parser.add_argument("--out", type=str, default=None, help="Output folder (default: ~/servo_logs/pace_<time>).")
    parser.add_argument("--dry-run", action="store_true", help="Read the pose and print the plan; move nothing.")
    args = parser.parse_args()

    robot = RobotInterface()
    center = robot.read_joint_positions()
    if np.isnan(center).any():
        sys.exit(f"No answer from: {[n for n, c in zip(robot.names, center) if np.isnan(c)]}")
    problems = check_limits(robot.names, center, np.degrees(args.amplitude))
    print_plan(robot, center, args)
    print("Servo firmware P gain:", robot.firmware_p_gains())
    if problems:
        sys.exit("\nNOT SAFE, not starting:\n  " + "\n  ".join(problems)
                 + "\nMove the joints toward the middle of their range (or lower --amplitude) and try again.")
    if args.dry_run:
        print("\nDry run: nothing moved.")
        return
    print("\nThe robot must hang by its base with the legs free, nothing in reach of the legs, power switch at hand.")
    if input("Type 'go' to start: ").strip().lower() != "go":
        sys.exit("Aborted.")

    t, targets_deg = chirp_trajectory(center, np.degrees(args.amplitude), args.duration, args.rate,
                                      args.min_frequency, args.max_frequency)
    measured_deg = None
    try:
        robot.start(center)
        time.sleep(1.0)  # let it settle at the center
        measured_deg, t_actual = record_real(robot, targets_deg, args.rate)
    except KeyboardInterrupt:
        print("\nInterrupted: nothing saved.")
    finally:
        robot.stop(center)
    if measured_deg is None:
        return

    period = np.diff(t_actual)
    print(f"Sample period: mean {period.mean() * 1000:.2f} ms, max {period.max() * 1000:.2f} ms "
          f"(wanted {1000 / args.rate:.2f} ms). Late samples (> 1.5x): {(period > 1.5 / args.rate).sum()}")
    out = args.out or os.path.expanduser(time.strftime("~/servo_logs/pace_%Y-%m-%d_%H-%M-%S"))
    os.makedirs(out, exist_ok=True)
    data = {"time": t, "dof_pos": np.radians(measured_deg), "des_dof_pos": np.radians(targets_deg),
            "time_actual": t_actual}
    np.savez(os.path.join(out, "chirp_data.npz"), joint_names=np.array(JOINT_NAMES), **data)
    try:
        import torch
        torch.save({k: torch.tensor(v, dtype=torch.float32) for k, v in data.items()}, os.path.join(out, "chirp_data.pt"))
    except ImportError:
        print("(torch not installed here: convert the .npz on the Mac, see the docstring)")
    print(f"Saved {out}/chirp_data.npz\nJoint order: {' '.join(JOINT_NAMES)}")


if __name__ == "__main__":
    main()
