"""Run a trained policy on the real robot, through the ESP32 bridge.

    uv run python scripts/run_policy.py                      # best checkpoint, stand still
    uv run python scripts/run_policy.py ckpt.pt --dry-run    # no torque: print what it would do

Steps: connect; measure the gyro bias (keep the robot still for 1 s); torque
on where the joints are; move slowly to the standing pose (all joints 0) over
3 s; wait for Start (page) or Enter; then run the policy at 50 Hz (as
trained) until STOP / Ctrl+C, which makes the joints limp.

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
MAX_TILT = 60.0  # deg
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
<div class="row"><button id="start">Start</button><span id="state" style="align-self:center">-</span></div>
<div id="info">vx 0.00  vy 0.00  turn 0.00</div>
<div id="pad"><div id="knob"></div></div>
<div class="row"><button id="left">&#9664; side</button><button id="right">side &#9654;</button></div>
<button id="stop">STOP</button>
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
    assert om.active_terms["actor"] == ["base_ang_vel", "projected_gravity", "joint_pos", "joint_vel",
                                        "actions", "command"], om.active_terms["actor"]
    robot = env.unwrapped.scene["robot"]
    assert list(robot.joint_names) == [f"joint_{n}" for n in NAMES], robot.joint_names
    assert torch.all(robot.data.default_joint_pos == 0)
    obs = env.get_observations()  # reused as the input container (actor + critic)
    return policy, obs


def sync_write_targets(port, angles_deg):
    """All six goal positions in one sync write (max speed, no reply)."""
    params = [GOAL_POSITION, 6]
    for name, angle in zip(NAMES, angles_deg):
        j = JOINTS[name]
        lo, hi = LIMITS[name.split("_")[0]]
        angle = min(max(angle, lo), hi)
        count = min(max(round(2048 + j["sign"] * (angle - j["ref"]) * 4096 / 360), 0), 4095)
        params += [j["id"], count & 0xFF, count >> 8, 0, 0, 0, 0]
    send(port, 0xFE, 0x83, params)


class GravityFilter:
    """Gravity direction in the base frame: integrate the gyro, pull slowly
    toward the (normalised) accelerometer. Fed every 5 ms IMU sample."""

    def __init__(self, bias):
        self.bias, self.g, self.last_seq = bias, None, -1

    def update(self, samples):
        for s in samples:
            if s["seq"] <= self.last_seq or not s["ok"]:
                continue
            dt = 0.005 if self.last_seq < 0 else min((s["seq"] - self.last_seq) * 0.005, 0.05)
            self.last_seq = s["seq"]
            w = np.array(s["gyro"]) * IMU_TO_BASE - self.bias
            a = np.array(s["accel"]) * IMU_TO_BASE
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
    parser.add_argument("--scale", type=float, default=1.0,
                        help="multiply the policy's joint offsets (e.g. 0.5 for a gentle first try)")
    args = parser.parse_args()

    remote = Remote()
    print("Loading", os.path.basename(args.checkpoint))
    policy, obs = load_policy(args.checkpoint, args.variant)
    port = open_port()
    time.sleep(0.3)
    n0 = len(port.states)
    time.sleep(0.2)
    if hasattr(port, "states") and len(port.states) == n0:
        sys.exit("No data from the ESP: close servo_web.py (only one program can use the port).")
    if not hasattr(port, "states"):
        sys.exit("Needs the ESP32 bridge (firmware/esp32_bridge).")

    print("Keep the robot still: measuring the gyro bias (1 s)...")
    time.sleep(1.2)
    recent = [s for s in list(port.imu)[-200:] if s["ok"]]
    if len(recent) < 100:
        sys.exit("No IMU data.")
    bias = np.mean([np.array(s["gyro"]) * IMU_TO_BASE for s in recent], axis=0)
    print("gyro bias [rad/s]:", bias.round(3))
    grav = GravityFilter(bias)
    g = grav.update(list(port.imu))
    print("gravity in base frame:", g.round(2), "(upright = 0 0 -1)")

    st = read_state(port)
    if any(st[n] is None for n in NAMES):
        sys.exit(f"Servos not answering: {[n for n in NAMES if st[n] is None]}")
    start = np.array([st[n]["angle"] for n in NAMES])

    if not args.dry_run:
        print("Torque on, moving to the standing pose over 3 s...")
        for n in NAMES:
            write_reg(port, JOINTS[n]["id"], ACCEL_REG, 0)  # no acceleration limit (like the sim)
        sync_write_targets(port, start)
        time.sleep(0.05)
        for n in NAMES:
            write_reg(port, JOINTS[n]["id"], TORQUE_ENABLE, 1)
        t0 = time.monotonic()
        while (f := (time.monotonic() - t0) / 3.0) < 1.0:
            sync_write_targets(port, start * (1 - f))
            time.sleep(0.02)
        sync_write_targets(port, np.zeros(6))
    remote.state = "ready: press Start"
    print("Press Start on the page, or Enter here (STOP / Ctrl+C stops and goes limp)...")
    commands = queue.Queue()

    def read_terminal():
        for line in sys.stdin:
            remote.start.set()  # the first Enter starts
            commands.put(line)
    threading.Thread(target=read_terminal, daemon=True).start()
    while not remote.start.is_set():
        if remote.stop.is_set():
            raise SystemExit(torque_off(port))
        time.sleep(0.05)
    while not commands.empty():
        commands.get()  # the Enter that started it
    remote.state = "running"
    typed = None  # command typed in the terminal (overrides the page until "x")
    last_action = np.zeros(6)
    os.makedirs(os.path.expanduser("~/servo_logs"), exist_ok=True)
    log_path = os.path.expanduser(time.strftime("~/servo_logs/policy_%Y-%m-%d_%H-%M-%S.csv"))
    rows = []
    t_start = next_tick = time.monotonic()
    tick = 0
    last_seq, stale = -1, 0
    try:
        while True:
            if remote.stop.is_set():
                print("STOP pressed"); break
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
            if any(st[n] is None for n in NAMES):
                print("Lost servo replies:", [n for n in NAMES if st[n] is None]); break
            imu = list(port.imu)
            g = grav.update(imu)
            w = np.array(imu[-1]["gyro"]) * IMU_TO_BASE - bias
            tilt = math.degrees(math.acos(max(-1.0, min(1.0, -g[2]))))
            if tilt > MAX_TILT:
                print(f"Tilt {tilt:.0f} deg: fell over?"); break
            q = np.radians([st[n]["angle"] for n in NAMES])
            dq = np.array([st[n]["speed"] for n in NAMES])
            actor = np.concatenate([w, g, q, dq, last_action, command]).astype(np.float32)
            obs["actor"][0] = torch.from_numpy(actor)
            with torch.no_grad():
                action = policy(obs)[0].numpy().astype(np.float64)
            last_action = action
            target = np.degrees(TROTTER_ACTION_SCALE * action * args.scale)
            if not args.dry_run:
                sync_write_targets(port, target)
            t = time.monotonic() - t_start
            rows.append([round(t, 4), *actor.round(4), *action.round(4), *target.round(2),
                         port.states[-1]["seq"]])
            if args.dry_run or tick % 25 == 0:
                print(f"t {t:6.2f}  tilt {tilt:4.1f}  g {g.round(2)}  q {np.degrees(q).round(0)}  "
                      f"target {target.round(0)}")
            tick += 1
            next_tick += POLICY_DT
            late = time.monotonic() - next_tick
            if late > 0.02:
                next_tick = time.monotonic()  # fell behind: don't try to catch up
            time.sleep(max(next_tick - time.monotonic(), 0))
    except KeyboardInterrupt:
        pass
    finally:
        torque_off(port)
        remote.state = "stopped (limp)"
        print("Limp.")
        with open(log_path, "w", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(["t", "w_x", "w_y", "w_z", "g_x", "g_y", "g_z", *(f"q_{n}" for n in NAMES),
                         *(f"dq_{n}" for n in NAMES), *(f"last_{n}" for n in NAMES), "cmd_vx", "cmd_vy",
                         "cmd_wz", *(f"action_{n}" for n in NAMES), *(f"target_{n}" for n in NAMES), "esp_seq"])
            wr.writerows(rows)
        print("Logged", len(rows), "steps to", log_path)


if __name__ == "__main__":
    main()
