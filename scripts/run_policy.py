"""Run a trained policy on the real robot, through the ESP32 bridge.

    uv run python scripts/run_policy.py                      # best checkpoint, stand still
    uv run python scripts/run_policy.py ckpt.pt --dry-run    # no torque: print what it would do

Steps: connect; measure the gyro bias (keep the robot still for 1 s); torque
on where the joints are; move to the standing pose (all joints 0) over
1 s; wait for Start (page) or Enter; then run the policy at 50 Hz (as
trained). STOP (page), a tilt over 60 deg or lost servo replies pause it:
limp until Resume (page) or Enter, which stands up in 1 s and restarts the
policy. Ctrl+C quits.

Driving: a little web page on port 8002 (open it on the phone, same Wi-Fi;
the URL is printed): joystick = forward/back + turn, two buttons = step
sideways, release = stand; arrow keys + A/D work on a computer. If the page
stops sending for 0.5 s the command goes back to 0 (stand). You can also
type a command + Enter in the terminal: "0.2 0 0" = vx [m/s], vy [m/s],
yaw rate [rad/s].

What the policy sees (same order and units as in training, see
velocity_env_cfg / mjlab's velocity recipe): gyro [rad/s], gravity direction
in the base frame, joint angles relative to the standing pose [rad], joint
velocities [rad/s], its own last output, the command. Target angle =
0.5 * output [rad] (TROTTER_ACTION_SCALE), sent as one sync write.

IMU: the chip is mounted upside down (x forward, z down), the simulation's
base frame is x forward, y left, z up: base = (x, -y, -z). Gravity comes from
a small filter (gyro integration, slowly pulled toward the accelerometer), so
leg-swing shaking doesn't reach the policy.

Safety: tilt over 60 deg (fell over) or lost servo replies -> limp. The ESP
also goes limp by itself if this script stops talking to it for 1 s.
Every run is logged to ~/servo_logs/policy_<time>.csv.
"""

import argparse
import collections
import csv
import http.server
import json
import math
import os
import queue
import socket
import sys
import threading
import time
from dataclasses import asdict

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from servo_angles import JOINTS, TORQUE_ENABLE, open_port, read_state, send, torque_off, write_reg  # noqa: E402

import trotter_rl.tasks  # noqa: E402,F401
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper  # noqa: E402
from mjlab.tasks.registry import load_rl_cfg, load_runner_cls  # noqa: E402

from trotter_rl.robot.trotter_constants import TROTTER_ACTION_SCALE  # noqa: E402
from trotter_rl.tasks.velocity_env_cfg import trotter_flat_env_cfg  # noqa: E402

TASK = "Trotter-Velocity-Flat"
DEFAULT_CKPT = os.path.join(os.path.dirname(__file__), "..", "checkpoints", "payload_front_model_4000.pt")
NAMES = list(JOINTS)  # simulation joint order (checked against the model below)
IMU_TO_BASE = np.array([1.0, -1.0, -1.0])  # chip upside down: base = (x, -y, -z)
LIMITS = {"thigh": (-180.0, 180.0), "hip": (-50.0, 50.0), "knee": (-112.5, 67.5)}  # deg
GOAL_POSITION, ACCEL_REG = 42, 41
POLICY_DT = 0.02  # 50 Hz, as trained (decimation 4 x 5 ms)
MAX_TILT = 35.0  # deg: past this it's falling (training resets there); pause before the policy flails
# Targets are clamped to these [deg]: past them the policy is off its training
# data (e.g. after a fall it sent the thighs to -270 deg, into the end stops).
TARGET_LIMITS = {"thigh": (-100.0, 100.0), "hip": (-45.0, 45.0), "knee": (-100.0, 60.0)}
IMU_CAL_FILE = os.path.join(os.path.dirname(__file__), "imu_calibration.json")
MAX_CMD = (0.3, 0.2, 1.0)  # vx [m/s], vy [m/s], yaw rate [rad/s] at full stick (training ranges)
WEB_PORT = 8002

PAGE = """<!doctype html><html><head><meta name="viewport" content="width=device-width,initial-scale=1,user-scalable=no">
<style>
body { margin:0; font:16px -apple-system,sans-serif; background:#111; color:#eee; touch-action:none; user-select:none;
       -webkit-user-select:none; display:flex; flex-direction:column; align-items:center; gap:14px; padding-top:14px }
#pad { width:min(80vw,340px); height:min(80vw,340px); border-radius:50%; background:#222; border:2px solid #444; position:relative }
#knob { width:90px; height:90px; border-radius:50%; background:#3a7bd5; position:absolute; left:50%; top:50%; transform:translate(-50%,-50%) }
.row { display:flex; gap:12px }
button { font-size:18px; padding:14px 20px; border-radius:12px; border:0; background:#333; color:#eee }
#stop { background:#c0392b; font-size:24px; padding:18px 60px; font-weight:700 }
#start { background:#27ae60 }
#info { font-variant-numeric:tabular-nums; color:#aaa }
</style></head><body>
<div class="row"><button id="start">Start / Resume</button><span id="state" style="align-self:center">-</span></div>
<div id="info">vx 0.00  vy 0.00  turn 0.00</div>
<div id="pad"><div id="knob"></div></div>
<div class="row"><button id="left">&#9664; side</button><button id="right">side &#9654;</button></div>
<button id="stop">STOP (limp)</button>
<div style="color:#777;font-size:13px">up/down = walk, left/right = turn. Keys: arrows, A/D = side. Release = stand.</div>
<script>
const MAX = MAX_CMD_JSON;
let sx = 0, sy = 0, side = 0, keys = {};
const pad = document.getElementById("pad"), knob = document.getElementById("knob");
function setStick(e) {
  const r = pad.getBoundingClientRect(), R = r.width / 2;
  let x = (e.clientX - r.left - R) / R, y = (e.clientY - r.top - R) / R;
  const n = Math.hypot(x, y); if (n > 1) { x /= n; y /= n; }
  sx = x; sy = y;
  knob.style.left = (50 + 50 * x) + "%"; knob.style.top = (50 + 50 * y) + "%";
}
function release() { sx = sy = 0; knob.style.left = knob.style.top = "50%"; }
pad.addEventListener("pointerdown", e => { pad.setPointerCapture(e.pointerId); setStick(e); });
pad.addEventListener("pointermove", e => { if (e.buttons || e.pointerType === "touch") setStick(e); });
pad.addEventListener("pointerup", release); pad.addEventListener("pointercancel", release);
for (const [id, v] of [["left", 1], ["right", -1]]) {
  const b = document.getElementById(id);
  b.addEventListener("pointerdown", () => side = v);
  for (const ev of ["pointerup", "pointerleave", "pointercancel"]) b.addEventListener(ev, () => side = 0);
}
addEventListener("keydown", e => { keys[e.key.toLowerCase()] = true; if (e.key.startsWith("Arrow")) e.preventDefault(); });
addEventListener("keyup", e => { keys[e.key.toLowerCase()] = false; });
document.getElementById("stop").onclick = () => fetch("/stop");
document.getElementById("start").onclick = () => fetch("/start");
function command() {
  let fwd = -sy, turn = -sx, lat = side;
  if (keys["arrowup"]) fwd = 1; if (keys["arrowdown"]) fwd = -1;
  if (keys["arrowleft"]) turn = 1; if (keys["arrowright"]) turn = -1;
  if (keys["a"]) lat = 1; if (keys["d"]) lat = -1;
  return [fwd * MAX[0], lat * MAX[1], turn * MAX[2]];
}
async function loop() {
  const c = command();
  document.getElementById("info").textContent =
    `vx ${c[0].toFixed(2)}  vy ${c[1].toFixed(2)}  turn ${c[2].toFixed(2)}`;
  try {
    const r = await (await fetch(`/cmd?vx=${c[0]}&vy=${c[1]}&wz=${c[2]}`)).json();
    document.getElementById("state").textContent = r.state;
  } catch (e) { document.getElementById("state").textContent = "no connection"; }
  setTimeout(loop, 50);
}
loop();
</script></body></html>"""


class Remote:
    """Phone / browser remote: the newest command, Start and STOP."""

    def __init__(self):
        self.command, self.t_cmd = np.zeros(3), 0.0
        self.start, self.stop = threading.Event(), threading.Event()
        self.state = "waiting"
        remote = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                path, _, query = self.path.partition("?")
                body = b"ok"
                if path == "/":
                    body = PAGE.replace("MAX_CMD_JSON", json.dumps(MAX_CMD)).encode()
                elif path == "/cmd":
                    q = dict(x.split("=") for x in query.split("&") if "=" in x)
                    try:
                        c = [float(q.get(k, 0)) for k in ("vx", "vy", "wz")]
                        remote.command = np.clip(c, -np.array(MAX_CMD), np.array(MAX_CMD))
                        remote.t_cmd = time.monotonic()
                    except ValueError:
                        pass
                    body = json.dumps({"state": remote.state}).encode()
                elif path == "/start":
                    remote.start.set()
                elif path == "/stop":
                    remote.stop.set()
                self.send_response(200)
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        server = http.server.ThreadingHTTPServer(("0.0.0.0", WEB_PORT), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:  # this computer's address on the Wi-Fi
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            sock.connect(("8.8.8.8", 80))
            ip = sock.getsockname()[0]
            sock.close()
        except OSError:
            ip = "localhost"
        print(f"Remote: open http://{ip}:{WEB_PORT} on your phone (same Wi-Fi)")

    def current(self):
        """The page's command, or 0 if it hasn't sent one for 0.5 s."""
        return self.command if time.monotonic() - self.t_cmd < 0.5 else np.zeros(3)


def load_policy(path, variant):
    if variant:
        os.environ["TROTTER_VARIANT"] = variant
    cfg = trotter_flat_env_cfg(play=True)
    cfg.scene.num_envs = 1
    agent = load_rl_cfg(TASK)
    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device="cpu"), clip_actions=agent.clip_actions)
    runner = (load_runner_cls(TASK) or MjlabOnPolicyRunner)(env, asdict(agent), device="cpu")
    runner.load(path, load_cfg={"actor": True}, strict=True, map_location="cpu")
    policy = runner.get_inference_policy(device="cpu")
    om = env.unwrapped.observation_manager
    # Actor terms and history lengths of this variant (e.g. novel: no
    # joint_vel, 5 joint angles; nogyro: no base_ang_vel, 3 gravity readings).
    layout = [(name, cfg.observations["actor"].terms[name].history_length or 1)
              for name in om.active_terms["actor"]]
    assert {n for n, _ in layout} <= {"base_ang_vel", "projected_gravity", "joint_pos", "joint_vel",
                                      "actions", "command"}, layout
    robot = env.unwrapped.scene["robot"]
    assert list(robot.joint_names) == [f"joint_{n}" for n in NAMES], robot.joint_names
    assert torch.all(robot.data.default_joint_pos == 0)
    obs = env.get_observations()  # reused as the input container (actor + critic)
    print("Policy inputs:", ", ".join(f"{n} x{h}" if h > 1 else n for n, h in layout))
    return policy, obs, ActorInput(layout)


class ActorInput:
    """Builds the actor vector like mjlab: terms in order; a term with
    history holds its last h readings, oldest first (filled with the first
    reading after a reset)."""

    def __init__(self, layout):
        self.layout = layout
        self.hist = {}

    def reset(self):
        self.hist = {}

    def __call__(self, values):
        parts = []
        for name, h in self.layout:
            v = np.asarray(values[name], dtype=np.float32)
            buf = self.hist.setdefault(name, collections.deque([v] * h, maxlen=h))
            buf.append(v)
            parts.extend(buf)
        return np.concatenate(parts)


def sync_write_targets(port, angles_deg):
    """All six goal positions in one sync write (max speed, no reply)."""
    params = [GOAL_POSITION, 6]
    for name, angle in zip(NAMES, angles_deg):
        j = JOINTS[name]
        lo, hi = TARGET_LIMITS[name.split("_")[0]]
        angle = min(max(angle, lo), hi)
        count = min(max(round(2048 + j["sign"] * (angle - j["ref"]) * 4096 / 360), 0), 4095)
        params += [j["id"], count & 0xFF, count >> 8, 0, 0, 0, 0]
    send(port, 0xFE, 0x83, params)


def rotation_to_down(g):
    """Rotation matrix taking the unit vector g to (0, 0, -1) (shortest rotation)."""
    g = np.asarray(g, dtype=float) / np.linalg.norm(g)
    down = np.array([0.0, 0.0, -1.0])
    v, c = np.cross(g, down), float(np.dot(g, down))
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx / (1 + c)


def load_imu_rotation():
    """Mounting correction from --calibrate-imu (identity if never calibrated)."""
    if not os.path.exists(IMU_CAL_FILE):
        print("IMU not calibrated (run --calibrate-imu): using the raw mounting")
        return np.eye(3)
    with open(IMU_CAL_FILE) as f:
        cal = json.load(f)
    print(f"IMU calibration: {cal['pitch_deg']:+.1f} deg pitch, {cal['roll_deg']:+.1f} deg roll corrected")
    return np.array(cal["rotation"])


class GravityFilter:
    """Gravity direction in the base frame: integrate the gyro, pull slowly
    toward the (normalised) accelerometer. Fed every 5 ms IMU sample."""

    def __init__(self, bias, rot=np.eye(3)):
        self.bias, self.rot, self.g, self.last_seq = bias, rot, None, -1

    def update(self, samples):
        for s in samples:
            if s["seq"] <= self.last_seq or not s["ok"]:
                continue
            dt = 0.005 if self.last_seq < 0 else min((s["seq"] - self.last_seq) * 0.005, 0.05)
            self.last_seq = s["seq"]
            w = self.rot @ (np.array(s["gyro"]) * IMU_TO_BASE) - self.bias
            a = self.rot @ (np.array(s["accel"]) * IMU_TO_BASE)
            g_acc = -a / max(np.linalg.norm(a), 1e-6)  # accel measures "up" at rest
            if self.g is None:
                self.g = g_acc
                continue
            self.g = self.g - np.cross(w, self.g) * dt  # rotate with the body
            # Trust the accelerometer more when it reads ~1 g (not shaking).
            k = 0.02 if abs(np.linalg.norm(a) - 9.81) < 2.0 else 0.002
            self.g = (1 - k) * self.g + k * g_acc
            self.g /= np.linalg.norm(self.g)
        return self.g


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("checkpoint", nargs="?", default=DEFAULT_CKPT)
    parser.add_argument("--variant", help="TROTTER_VARIANT the checkpoint was trained with")
    parser.add_argument("--dry-run", action="store_true", help="no torque: just print obs and actions")
    parser.add_argument("--calibrate-imu", action="store_true",
                        help="stand up, then measure how the IMU is mounted (hold the robot upright, feet flat)")
    parser.add_argument("--scale", type=float, default=1.0,
                        help="multiply the policy's joint offsets (e.g. 0.5 for a gentle first try)")
    args = parser.parse_args()

    remote = Remote()
    print("Loading", os.path.basename(args.checkpoint))
    policy, obs, actor_input = load_policy(args.checkpoint, args.variant)
    port = open_port()
    time.sleep(0.3)
    n0 = len(port.states)
    time.sleep(0.2)
    if hasattr(port, "states") and len(port.states) == n0:
        sys.exit("No data from the ESP: close servo_web.py (only one program can use the port).")
    if not hasattr(port, "states"):
        sys.exit("Needs the ESP32 bridge (firmware/esp32_bridge).")

    rot = np.eye(3) if args.calibrate_imu else load_imu_rotation()
    for attempt in range(10):
        print("Keep the robot still: measuring the gyro bias (1 s)...")
        time.sleep(1.2)
        recent = [s for s in list(port.imu)[-200:] if s["ok"]]
        if len(recent) < 100:
            sys.exit("No IMU data.")
        gyros = np.array([rot @ (np.array(s["gyro"]) * IMU_TO_BASE) for s in recent])
        bias, spread = gyros.mean(axis=0), gyros.std(axis=0).max()
        if spread < 0.03 and np.abs(bias).max() < 0.15:
            break
        print(f"  the robot moved (spread {spread:.3f} rad/s, bias {bias.round(3)}): again")
    else:
        sys.exit("Couldn't measure the gyro bias: the robot keeps moving.")
    print("gyro bias [rad/s]:", bias.round(3))
    grav = GravityFilter(bias, rot)
    g = grav.update(list(port.imu))
    print("gravity in base frame:", g.round(2), "(upright = 0 0 -1)")

    st = read_state(port)
    if any(st[n] is None for n in NAMES):
        sys.exit(f"Servos not answering: {[n for n in NAMES if st[n] is None]}")

    def stand_up(seconds):
        """Torque on where the joints are, then move to the standing pose."""
        if args.dry_run:
            return
        st = read_state(port)
        start = np.array([st[n]["angle"] if st[n] else 0.0 for n in NAMES])
        for n in NAMES:
            write_reg(port, JOINTS[n]["id"], ACCEL_REG, 0)  # no acceleration limit (like the sim)
        sync_write_targets(port, start)
        time.sleep(0.05)
        for n in NAMES:
            write_reg(port, JOINTS[n]["id"], TORQUE_ENABLE, 1)
        t0 = time.monotonic()
        while (f := (time.monotonic() - t0) / seconds) < 1.0:
            sync_write_targets(port, start * (1 - f))
            grav.update(list(port.imu))
            time.sleep(0.02)
        sync_write_targets(port, np.zeros(6))

    commands = queue.Queue()

    def read_terminal():
        for line in sys.stdin:
            if not line.strip():
                remote.start.set()  # Enter = Start / Resume
            else:
                commands.put(line)
    threading.Thread(target=read_terminal, daemon=True).start()

    def wait_for_start(state):
        """Limp until Start / Resume (page) or Enter (terminal)."""
        remote.state = state
        remote.start.clear()
        remote.stop.clear()
        print(f"{state}: press Start/Resume on the page or Enter here (Ctrl+C quits)")
        upright_since = None
        while True:
            g = grav.update(list(port.imu))  # keep the gravity filter current
            tilt = math.degrees(math.acos(max(-1.0, min(1.0, -g[2]))))
            upright_since = (upright_since or time.monotonic()) if tilt < 10.0 else None
            if remote.start.is_set():
                if upright_since and time.monotonic() - upright_since > 0.5:
                    break
                remote.state = f"hold it upright first (tilt {tilt:.0f} deg)"
                if not getattr(wait_for_start, "warned", False):
                    print(f"Not upright (tilt {tilt:.0f} deg): hold it upright, it starts by itself")
                    wait_for_start.warned = True
            time.sleep(0.02)
        wait_for_start.warned = False
        remote.stop.clear()

    if args.dry_run:
        print("Dry run: torque stays OFF (nothing moves). Hold the robot to watch the tilt.")
    else:
        print("Torque on, moving to the standing pose over 1 s...")
    stand_up(1.0)
    if args.calibrate_imu:
        input("Hold the robot upright on the floor, both feet flat, then press Enter (2 s)... ")
        t0, acc = time.monotonic(), []
        while time.monotonic() - t0 < 2.0:
            acc += [np.array(s["accel"]) * IMU_TO_BASE for s in list(port.imu)[-10:] if s["ok"]]
            time.sleep(0.05)
        g = -np.mean(acc, axis=0)
        g /= np.linalg.norm(g)
        cal = {"g_measured": g.round(4).tolist(), "rotation": rotation_to_down(g).round(6).tolist(),
               "pitch_deg": round(math.degrees(math.asin(max(-1, min(1, g[0])))), 2),
               "roll_deg": round(math.degrees(math.asin(max(-1, min(1, -g[1])))), 2)}
        with open(IMU_CAL_FILE, "w") as f:
            json.dump(cal, f, indent=1)
        torque_off(port)
        print(f"Measured gravity {g.round(3)} (level = 0 0 -1): {cal['pitch_deg']:+.1f} deg pitch, "
              f"{cal['roll_deg']:+.1f} deg roll. Saved to {IMU_CAL_FILE}; every run now corrects it.")
        return
    wait_for_start("ready")
    remote.state = "running"
    typed = None  # command typed in the terminal (overrides the page until "x")
    last_action = np.zeros(6)
    os.makedirs(os.path.expanduser("~/servo_logs"), exist_ok=True)
    ckpt = os.path.splitext(os.path.basename(args.checkpoint))[0]
    log_path = os.path.expanduser(time.strftime(f"~/servo_logs/policy_%Y-%m-%d_%H-%M-%S_{ckpt}.csv"))
    rows = []
    # Written as it goes (flushed every 0.5 s), so a crash or a USB dropout
    # loses at most the last half second.
    log_file = open(log_path, "w", newline="")
    log_writer = csv.writer(log_file)
    log_writer.writerow(["t", "w_x", "w_y", "w_z", "g_x", "g_y", "g_z", *(f"q_{n}" for n in NAMES),
                        *(f"dq_{n}" for n in NAMES), *(f"last_{n}" for n in NAMES), "cmd_vx", "cmd_vy",
                        "cmd_wz", *(f"action_{n}" for n in NAMES), *(f"target_{n}" for n in NAMES), "esp_seq",
                        "volts_min", "amps_total", "segment", "bus_us_max", "missing_ids"])
    t_start = next_tick = time.monotonic()
    tick = 0
    last_seq, stale = -1, 0
    missed = {n: 0 for n in NAMES}  # replies a servo didn't give, whole run
    missing_run, last_good = {n: 0 for n in NAMES}, {}
    last_logged_seq = -1
    segment = 0  # +1 after every pause
    at_limit = 0  # policy steps in a row with a target past the limits
    last_imu_seq = -1

    def pause(reason):
        """Limp, wait for Resume, then stand up in 1 s and restart the policy."""
        nonlocal last_action, next_tick, segment, last_seq, stale
        torque_off(port)
        print(f"Paused ({reason}): limp.")
        wait_for_start(f"paused ({reason})")
        print("Resuming: standing up in 1 s...")
        stand_up(1.0)
        last_action = np.zeros(6)
        actor_input.reset()
        segment += 1
        last_seq, stale = -1, 0
        remote.state = "running"
        next_tick = time.monotonic()

    try:
        while True:
            if remote.stop.is_set():
                pause("STOP pressed")
                continue
            while not commands.empty():
                parts = commands.get().split()
                if parts == ["x"]:
                    typed = None
                    print("command: from the page")
                    continue
                try:
                    vals = [float(x) for x in parts][:3]
                    typed = np.array(vals + [0.0] * (3 - len(vals)))
                    print("command:", typed, '("x" + Enter: back to the page)')
                except ValueError:
                    print('type e.g. "0.2 0 0" (vx vy yaw)')
            command = typed if typed is not None else remote.current()
            seq = port.states[-1]["seq"] if port.states else -1
            stale = stale + 1 if seq == last_seq else 0
            last_seq = seq
            if stale >= 3:  # no new data from the ESP for 60 ms (another program on the port?)
                print("ESP data stopped (is servo_web.py still running?)"); break
            st = read_state(port)
            # A servo that misses a reply: use its last reading for up to 5
            # steps (100 ms), then pause. Counted per servo (printed on exit).
            for n in NAMES:
                if st[n] is None:
                    missed[n] += 1
                    missing_run[n] += 1
                    st[n] = last_good.get(n)
                else:
                    missing_run[n] = 0
                    last_good[n] = st[n]
            gone = [n for n in NAMES if st[n] is None or missing_run[n] > 5]
            if gone:
                pause(f"lost servo replies: {gone} (missed so far: {dict(missed)})")
                continue
            imu = list(port.imu)
            g = grav.update(imu)
            # Gyro: mean of the IMU samples since the last policy step (~4 at
            # 200 Hz), not just the newest one: foot strikes put spikes on the
            # gyro (real stepping: pitch-rate spikes to 5 rad/s, sim < 1).
            fresh = [x for x in imu[-8:] if x["seq"] > last_imu_seq and x["ok"]] or imu[-1:]
            last_imu_seq = imu[-1]["seq"]
            w = rot @ (np.mean([x["gyro"] for x in fresh], axis=0) * IMU_TO_BASE) - bias
            tilt = math.degrees(math.acos(max(-1.0, min(1.0, -g[2]))))
            if tilt > MAX_TILT:
                pause(f"tilt {tilt:.0f} deg")
                continue
            q = np.radians([st[n]["angle"] for n in NAMES])
            dq = np.array([st[n]["speed"] for n in NAMES])
            actor = actor_input({"base_ang_vel": w, "projected_gravity": g, "joint_pos": q,
                                 "joint_vel": dq, "actions": last_action, "command": command})
            obs["actor"][0] = torch.from_numpy(actor)
            with torch.no_grad():
                action = policy(obs)[0].numpy().astype(np.float64)
            last_action = action
            target = np.degrees(TROTTER_ACTION_SCALE * action * args.scale)
            # Targets past the limits for 0.2 s: it's flailing (fallen), pause.
            over = any(not (TARGET_LIMITS[n.split("_")[0]][0] <= a <= TARGET_LIMITS[n.split("_")[0]][1])
                       for n, a in zip(NAMES, target))
            at_limit = at_limit + 1 if over else 0
            if at_limit >= 10:
                at_limit = 0
                pause("targets at the joint limits (fallen?)")
                continue
            if not args.dry_run:
                sync_write_targets(port, target)
            t = time.monotonic() - t_start
            volts = min(st[n]["volts"] for n in NAMES)
            amps = sum(st[n]["current"] for n in NAMES)
            # ESP ticks since the last step: slowest servo-bus time, and which
            # servo ids were missing in any of them (diagnosing lost replies).
            fresh_states = [x for x in list(port.states)[-12:] if x["seq"] > last_logged_seq]
            last_logged_seq = port.states[-1]["seq"]
            bus_max = max((x["bus_us"] for x in fresh_states), default=0)
            missing_ids = sorted({i for x in fresh_states for i in range(1, 7) if i not in x["servos"]})
            rows.append([round(t, 4), *actor.round(4), *action.round(4), *target.round(2),
                         port.states[-1]["seq"], volts, round(amps, 3), segment,
                         bus_max, " ".join(map(str, missing_ids))])
            log_writer.writerow(rows[-1])
            if len(rows) % 25 == 0:
                log_file.flush()
            if args.dry_run or tick % 25 == 0:
                print(f"t {t:6.2f}  tilt {tilt:4.1f}  {volts:.1f} V {amps:4.1f} A  q {np.degrees(q).round(0)}  "
                      f"target {target.round(0)}")
            tick += 1
            next_tick += POLICY_DT
            if time.monotonic() > next_tick:
                next_tick = time.monotonic()  # late: start the next step now, don't catch up with a double step
            time.sleep(max(next_tick - time.monotonic(), 0))
    except KeyboardInterrupt:
        pass
    finally:
        log_file.close()  # rows are already on disk (written every step)
        print("Logged", len(rows), "steps to", log_path)
        try:
            torque_off(port)
            print("Limp.")
        except Exception as e:  # e.g. the ESP's USB dropped out: its watchdog goes limp within 1 s
            print(f"Couldn't switch torque off ({e}); the ESP watchdog does it 1 s after the link is lost.")
        remote.state = "stopped (limp)"
        print("Missed servo replies:", missed, f"(of {len(rows)} steps)")
        if getattr(port, "hello", None):
            print("ESP:", port.hello, "(retry = failed/total single-servo re-reads)")


if __name__ == "__main__":
    main()
