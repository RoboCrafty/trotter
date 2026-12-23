"""Run an exported policy on the Raspberry Pi (numpy only, no mjlab/torch).

    python3 pi_policy.py clean_bam_model_3000.npz            # run (Start on the page)
    python3 pi_policy.py clean_bam_model_3000.npz --dry-run  # no torque: watch obs / actions
    python3 pi_policy.py --calibrate-imu                     # once: how the IMU is mounted

Export the .npz on the laptop first: uv run python scripts/export_policy.py <ckpt.pt>.
Copy to the Pi: pi_policy.py, servo_angles.py, pi_imu.py, esp_bridge.py and the .npz.

Web pages (phone on the same Wi-Fi / the Pi's hotspot):
  http://<pi>:8002  joystick remote: Start/Resume, STOP, walk/turn/side
  http://<pi>:8003  live dashboard: state, IMU, gravity, joints, targets, power, timing

Same behaviour as run_policy.py: gyro bias (keep still 1 s), torque on, stand
up over 1 s, wait for Start, policy at the step it was trained with (stored in the .npz). STOP, a tilt over 35 deg, lost
servo replies or targets stuck at the limits -> limp until Resume. Ctrl+C
quits (limp). Every run is logged to ~/servo_logs/policy_<time>.csv (policy inputs and actions)
and policy_<time>_servo.csv (target vs measured angle per joint, servo_web.py's format).

IMU mounting: same as run_policy.py (chip upside down, x forward, plus the
pitch/roll correction in imu_calibration.json if present). Only if the chip
is ever mounted differently: --calibrate-imu measures any orientation with
two holds (upright, then nose-down) into imu_calibration_pi.json.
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

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from servo_angles import JOINTS, TORQUE_ENABLE, open_port, read_state, send, torque_off, write_reg  # noqa: E402

try:
    from gamepad import start_gamepad
except ImportError as e:  # e.g. python3-evdev missing: the phone page and Enter still work
    print("No gamepad support:", e)
    start_gamepad = None

NAMES = list(JOINTS)  # simulation joint order (checked against the export)
GOAL_POSITION, ACCEL_REG = 42, 41
POLICY_DT = 0.02  # 50 Hz: only the fallback for an .npz that doesn't store its step
MAX_TILT = 35.0  # deg: past this it's falling
TARGET_LIMITS = {"thigh": (-100.0, 100.0), "hip": (-45.0, 45.0), "knee": (-100.0, 60.0)}  # deg
MAX_CMD = (0.5, 0.5, 1.5)  # vx [m/s], vy [m/s], yaw rate [rad/s] at full stick
REMOTE_PORT, DASH_PORT = 8002, 8003
IMU_CAL_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "imu_calibration_pi.json")


##
# Policy
##

class NumpyPolicy:
    """The actor MLP from export_policy.py: obs vector -> action (mean)."""

    def __init__(self, path):
        data = np.load(path)
        self.meta = json.loads(str(data["meta"]))
        n = self.meta["n_layers"]
        self.w = [data[f"w{i}"] for i in range(n)]
        self.b = [data[f"b{i}"] for i in range(n)]
        if self.meta["activation"] != "elu":
            raise ValueError(f"activation {self.meta['activation']} not supported")

    def __call__(self, x):
        x = np.asarray(x, dtype=np.float32)
        for i, (w, b) in enumerate(zip(self.w, self.b)):
            x = w @ x + b
            if i < len(self.w) - 1:
                x = np.where(x > 0, x, np.expm1(np.minimum(x, 0)))  # ELU
        clip = self.meta.get("clip_actions")
        return np.clip(x, -clip, clip) if clip else x


class ActorInput:
    """Actor vector like mjlab: terms in order; a term with history holds its
    last h readings, oldest first (filled with the first reading after a reset)."""

    def __init__(self, layout):
        self.layout = layout
        self.hist = {}

    def reset(self):
        self.hist = {}

    def __call__(self, values):
        parts = []
        for name, size, h in self.layout:
            v = np.asarray(values[name], dtype=np.float32)
            assert v.shape == (size,), (name, v.shape, size)
            buf = self.hist.setdefault(name, collections.deque([v] * h, maxlen=h))
            buf.append(v)
            parts.extend(buf)
        return np.concatenate(parts)


##
# IMU
##

# run_policy.py's calibration (ESP setup, same chip mounting): chip upside
# down, base = (x, -y, -z), then a small measured pitch/roll correction.
OLD_CAL_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "imu_calibration.json")
IMU_TO_BASE = np.diag([1.0, -1.0, -1.0])


def load_imu_rotation():
    """Chip axes -> base axes: from --calibrate-imu, else run_policy's calibration."""
    if os.path.exists(IMU_CAL_FILE):
        with open(IMU_CAL_FILE) as f:
            return np.array(json.load(f)["chip_to_base"])
    if os.path.exists(OLD_CAL_FILE):
        with open(OLD_CAL_FILE) as f:
            cal = json.load(f)
        print(f"IMU: run_policy's calibration ({cal['pitch_deg']:+.1f} deg pitch, {cal['roll_deg']:+.1f} deg roll)")
        return np.array(cal["rotation"]) @ IMU_TO_BASE
    print("IMU not calibrated: assuming the usual mounting (chip upside down, x forward)")
    return IMU_TO_BASE


class GravityFilter:
    """Gravity direction in the base frame: integrate the gyro, pull slowly
    toward the (normalised) accelerometer. Fed every IMU sample."""

    def __init__(self, bias, rot):
        self.bias, self.rot, self.g, self.last_seq, self.last_t = bias, rot, None, -1, None

    def update(self, samples):
        for s in samples:
            if s["seq"] <= self.last_seq or not s["ok"]:
                continue
            dt = 0.005 if self.last_t is None else min(max(s["t"] - self.last_t, 0.0), 0.05)
            self.last_seq, self.last_t = s["seq"], s["t"]
            w = self.rot @ np.array(s["gyro"]) - self.bias
            a = self.rot @ np.array(s["accel"])
            g_acc = -a / max(np.linalg.norm(a), 1e-6)  # accel measures "up" at rest
            if self.g is None:
                self.g = g_acc
                continue
            self.g = self.g - np.cross(w, self.g) * dt  # rotate with the body
            k = 0.02 if abs(np.linalg.norm(a) - 9.81) < 2.0 else 0.002  # trust accel when ~1 g
            self.g = (1 - k) * self.g + k * g_acc
            self.g /= np.linalg.norm(self.g)
        return self.g


def mean_accel(port, seconds):
    t0, acc = time.monotonic(), []
    while time.monotonic() - t0 < seconds:
        acc += [s["accel"] for s in list(port.imu)[-10:] if s["ok"]]
        time.sleep(0.05)
    a = np.mean(acc, axis=0)
    return a / np.linalg.norm(a)


def calibrate_imu(port):
    """Chip axes -> base axes (x forward, y left, z up) from two holds."""
    torque_off(port)
    input("1/2: hold the robot upright (as if standing), keep still, press Enter (2 s)... ")
    up = mean_accel(port, 2.0)  # base +z in chip axes
    input("2/2: tilt it NOSE DOWN by ~30 deg (lean forward), keep still, press Enter (2 s)... ")
    up2 = mean_accel(port, 2.0)
    # Nose down: the "up" vector leans toward base +x.
    fwd = up2 - np.dot(up2, up) * up
    tilt = math.degrees(math.asin(min(1.0, np.linalg.norm(fwd))))
    if tilt < 10:
        sys.exit(f"Only {tilt:.0f} deg of tilt measured: tilt it more and try again.")
    x = fwd / np.linalg.norm(fwd)
    z = up
    y = np.cross(z, x)
    rot = np.array([x, y, z])  # rows: base axes in chip coordinates -> base = rot @ chip
    with open(IMU_CAL_FILE, "w") as f:
        json.dump({"chip_to_base": rot.round(6).tolist(), "up_chip": up.round(4).tolist(),
                   "tilt_deg": round(tilt, 1)}, f, indent=1)
    print(f"Tilt measured {tilt:.0f} deg. Chip -> base:\n{rot.round(2)}\nSaved to {IMU_CAL_FILE}"
          f"  (save it on the SD card: sudo keep {os.path.basename(IMU_CAL_FILE)})")


##
# Servos
##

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


##
# Web: remote (8002) and dashboard (8003)
##

REMOTE_PAGE = """<!doctype html><html><head><meta name="viewport" content="width=device-width,initial-scale=1,user-scalable=no">
<title>Trotter remote</title><style>
body { margin:0; font:16px -apple-system,sans-serif; background:#111; color:#eee; touch-action:none; user-select:none;
       -webkit-user-select:none; display:flex; flex-direction:column; align-items:center; gap:14px; padding-top:14px }
#pad { width:min(80vw,340px); height:min(80vw,340px); border-radius:50%; background:#222; border:2px solid #444; position:relative }
#knob { width:90px; height:90px; border-radius:50%; background:#3a7bd5; position:absolute; left:50%; top:50%; transform:translate(-50%,-50%) }
.row { display:flex; gap:12px }
button { font-size:18px; padding:14px 20px; border-radius:12px; border:0; background:#333; color:#eee }
#stop { background:#c0392b; font-size:24px; padding:18px 60px; font-weight:700 }
#start { background:#27ae60 }
#info { font-variant-numeric:tabular-nums; color:#aaa }
#side { flex:1; height:44px; accent-color:#3a7bd5 }
a { color:#6af }
</style></head><body>
<div class="row"><button id="start">Start / Resume</button><span id="state" style="align-self:center">-</span></div>
<div id="info">vx 0.00  vy 0.00  turn 0.00</div>
<div id="pad"><div id="knob"></div></div>
<div class="row" style="align-items:center;width:min(90vw,380px)"><span>&#9664; side</span>
 <input id="side" type="range" min="-1" max="1" step="0.05" value="0"><span>side &#9654;</span></div>
<button id="stop">STOP (limp)</button>
<div style="color:#777;font-size:13px">up/down = walk, left/right = turn, slider = side. Keys: arrows, A/D = side. Release = stand.
 &nbsp; <a id="dash" href="#">dashboard</a></div>
<script>
const MAX = MAX_CMD_JSON;
document.getElementById("dash").href = location.protocol + "//" + location.hostname + ":DASH_PORT";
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
// Side slider: left = step left (+vy), proportional; springs back to 0 (stand) when released.
const slider = document.getElementById("side");
slider.addEventListener("input", () => side = -parseFloat(slider.value));
for (const ev of ["pointerup", "pointercancel", "touchend", "change", "blur"])
  slider.addEventListener(ev, () => { slider.value = 0; side = 0; });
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
  document.getElementById("info").textContent = `vx ${c[0].toFixed(2)}  vy ${c[1].toFixed(2)}  turn ${c[2].toFixed(2)}`;
  try {
    const r = await (await fetch(`/cmd?vx=${c[0]}&vy=${c[1]}&wz=${c[2]}`)).json();
    document.getElementById("state").textContent = r.state;
  } catch (e) { document.getElementById("state").textContent = "no connection"; }
  setTimeout(loop, 50);
}
loop();
</script></body></html>"""

DASH_PAGE = """<!doctype html><html><head><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Trotter dashboard</title><style>
body { margin:0; padding:10px; font:14px -apple-system,sans-serif; background:#0e1116; color:#d8dee9 }
h1 { font-size:18px; margin:4px 0 10px } .muted { color:#7a8494 }
.grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(320px,1fr)); gap:10px }
.card { background:#161b22; border:1px solid #262c36; border-radius:10px; padding:10px }
.card h2 { font-size:13px; margin:0 0 6px; color:#9aa4b2; font-weight:600; text-transform:uppercase; letter-spacing:.04em }
.tiles { display:grid; grid-template-columns:repeat(auto-fit,minmax(110px,1fr)); gap:8px; margin-bottom:10px }
.tile { background:#161b22; border:1px solid #262c36; border-radius:10px; padding:8px 10px }
.tile .v { font-size:20px; font-variant-numeric:tabular-nums } .tile .k { font-size:12px; color:#7a8494 }
canvas { width:100%; height:140px; display:block }
table { width:100%; border-collapse:collapse; font-variant-numeric:tabular-nums }
td, th { padding:3px 4px; text-align:right; border-bottom:1px solid #222831 } th { color:#7a8494; font-weight:500 }
td:first-child, th:first-child { text-align:left }
.legend span { margin-right:10px; font-size:12px } .bad { color:#ff6b6b } .ok { color:#5fd38d }
</style></head><body>
<h1>Trotter <span id="state" class="muted">connecting...</span> <a id="remote" href="#" style="color:#6af;font-size:13px">remote</a></h1>
<div class="tiles">
 <div class="tile"><div class="v" id="t_tilt">-</div><div class="k">tilt [deg]</div></div>
 <div class="tile"><div class="v" id="t_volts">-</div><div class="k">min servo volts</div></div>
 <div class="tile"><div class="v" id="t_amps">-</div><div class="k">total amps</div></div>
 <div class="tile"><div class="v" id="t_loop">-</div><div class="k">loop [ms] / missed</div></div>
 <div class="tile"><div class="v" id="t_cmd">-</div><div class="k">command vx vy wz</div></div>
 <div class="tile"><div class="v" id="t_temp">-</div><div class="k">max servo temp [C]</div></div>
</div>
<div class="grid">
 <div class="card"><h2>Gyro (base frame) [rad/s]</h2><canvas id="c_gyro"></canvas><div class="legend" id="l_gyro"></div></div>
 <div class="card"><h2>Gravity (base frame)</h2><canvas id="c_grav"></canvas><div class="legend" id="l_grav"></div></div>
 <div class="card"><h2>Joint angles [deg]</h2><canvas id="c_q"></canvas><div class="legend" id="l_q"></div></div>
 <div class="card"><h2>Targets [deg]</h2><canvas id="c_tgt"></canvas><div class="legend" id="l_tgt"></div></div>
 <div class="card"><h2>Current [A] per joint</h2><canvas id="c_amp"></canvas><div class="legend" id="l_amp"></div></div>
 <div class="card"><h2>Joints now</h2><table id="joints"></table></div>
</div>
<script>
document.getElementById("remote").href = location.protocol + "//" + location.hostname + ":REMOTE_PORT";
const NAMES = NAMES_JSON, N = 250;  // 5 s at 50 Hz
const C3 = ["#ff6b6b", "#5fd38d", "#5fa8ff"];
const C6 = ["#ff6b6b", "#ffb86b", "#f5e663", "#5fd38d", "#5fa8ff", "#c38bff"];
const hist = [];
function legend(id, labels, colors) {
  document.getElementById(id).innerHTML = labels.map((l, i) => `<span style="color:${colors[i]}">&#9632; ${l}</span>`).join("");
}
legend("l_gyro", ["x roll", "y pitch", "z yaw"], C3); legend("l_grav", ["x", "y", "z"], C3);
for (const id of ["l_q", "l_tgt", "l_amp"]) legend(id, NAMES, C6);
function plot(id, key, colors, minRange) {
  const c = document.getElementById(id), dpr = devicePixelRatio || 1;
  c.width = c.clientWidth * dpr; c.height = c.clientHeight * dpr;
  const g = c.getContext("2d"); g.clearRect(0, 0, c.width, c.height);
  const rows = hist.filter(h => h[key]); if (rows.length < 2) return;
  let lo = Infinity, hi = -Infinity;
  for (const r of rows) for (const v of r[key]) { lo = Math.min(lo, v); hi = Math.max(hi, v); }
  const mid = (lo + hi) / 2, half = Math.max((hi - lo) / 2, minRange / 2) * 1.1; lo = mid - half; hi = mid + half;
  const y = v => c.height - (v - lo) / (hi - lo) * c.height, x = i => i / (N - 1) * c.width;
  g.strokeStyle = "#2a313c"; g.lineWidth = 1; g.beginPath(); g.moveTo(0, y(0)); g.lineTo(c.width, y(0)); g.stroke();
  g.fillStyle = "#7a8494"; g.font = (11 * dpr) + "px sans-serif";
  g.fillText(hi.toFixed(2), 4, 12 * dpr); g.fillText(lo.toFixed(2), 4, c.height - 4);
  const off = N - rows.length;
  g.lineWidth = 1.5 * dpr;
  for (let k = 0; k < rows[0][key].length; k++) {
    g.strokeStyle = colors[k]; g.beginPath();
    rows.forEach((r, i) => i ? g.lineTo(x(off + i), y(r[key][k])) : g.moveTo(x(off + i), y(r[key][k])));
    g.stroke();
  }
}
function fmt(v, d) { return v == null ? "-" : v.toFixed(d); }
function render() {
  const s = hist[hist.length - 1]; if (!s) return;
  document.getElementById("state").textContent = s.state;
  document.getElementById("t_tilt").textContent = fmt(s.tilt, 1);
  const tv = document.getElementById("t_volts"); tv.textContent = fmt(s.volts, 2);
  tv.className = "v " + (s.volts != null && s.volts < 6.5 ? "bad" : "ok");
  document.getElementById("t_amps").textContent = fmt(s.amps, 2);
  document.getElementById("t_loop").textContent = fmt(s.loop_ms, 1) + " / " + s.missed;
  document.getElementById("t_cmd").textContent = s.cmd.map(v => v.toFixed(2)).join(" ");
  document.getElementById("t_temp").textContent = fmt(s.temp, 0);
  plot("c_gyro", "gyro", C3, 0.5); plot("c_grav", "grav", C3, 0.2);
  plot("c_q", "q", C6, 10); plot("c_tgt", "target", C6, 10); plot("c_amp", "amps_j", C6, 0.5);
  let t = "<tr><th>joint</th><th>angle</th><th>target</th><th>speed</th><th>A</th><th>V</th><th>C</th></tr>";
  NAMES.forEach((n, i) => {
    t += `<tr><td>${n}</td><td>${fmt(s.q && s.q[i], 1)}</td><td>${fmt(s.target && s.target[i], 1)}</td>` +
         `<td>${fmt(s.dq && s.dq[i], 2)}</td><td>${fmt(s.amps_j && s.amps_j[i], 2)}</td>` +
         `<td>${fmt(s.volts_j && s.volts_j[i], 1)}</td><td>${fmt(s.temp_j && s.temp_j[i], 0)}</td></tr>`;
  });
  document.getElementById("joints").innerHTML = t;
}
const es = new EventSource("/stream");
es.onmessage = e => { hist.push(JSON.parse(e.data)); if (hist.length > N) hist.shift(); };
es.onerror = () => { document.getElementById("state").textContent = "no connection (retrying)"; };
setInterval(render, 100);
</script></body></html>"""


def local_ip():
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.connect(("8.8.8.8", 80))
        ip = sock.getsockname()[0]
        sock.close()
        return ip
    except OSError:
        return "10.42.0.1"  # the Pi's own hotspot


class Web:
    """Remote (commands, Start, STOP) on REMOTE_PORT and a live dashboard
    (server-sent events, ~25 Hz) on DASH_PORT."""

    def __init__(self):
        self.command, self.t_cmd = np.zeros(3), 0.0
        self.start, self.stop = threading.Event(), threading.Event()
        self.state = "starting"
        self.snapshot = None  # latest dashboard sample (dict), set by the control loop
        self.snap_cv = threading.Condition()
        web = self

        class Remote(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                path, _, query = self.path.partition("?")
                body, ctype = b"ok", "text/plain"
                if path == "/":
                    body = (REMOTE_PAGE.replace("MAX_CMD_JSON", json.dumps(MAX_CMD))
                            .replace("DASH_PORT", str(DASH_PORT)).encode())
                    ctype = "text/html"
                elif path == "/cmd":
                    q = dict(x.split("=", 1) for x in query.split("&") if "=" in x)
                    try:
                        c = [float(q.get(k, 0)) for k in ("vx", "vy", "wz")]
                        web.command = np.clip(c, -np.array(MAX_CMD), np.array(MAX_CMD))
                        web.t_cmd = time.monotonic()
                    except ValueError:
                        pass
                    body, ctype = json.dumps({"state": web.state}).encode(), "application/json"
                elif path == "/start":
                    web.start.set()
                elif path == "/stop":
                    web.stop.set()
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        class Dash(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path == "/stream":
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()
                    last = None
                    try:
                        while True:
                            with web.snap_cv:
                                web.snap_cv.wait(timeout=1.0)
                                snap = web.snapshot
                            if snap is None or snap is last:
                                snap = dict(snap or {}, state=web.state)  # keep-alive while paused
                            last = snap
                            self.wfile.write(b"data: " + json.dumps(snap).encode() + b"\n\n")
                            self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError):
                        return
                body = DASH_PAGE.replace("NAMES_JSON", json.dumps(NAMES)).replace(
                    "REMOTE_PORT", str(REMOTE_PORT)).encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/html")
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        for port, handler in ((REMOTE_PORT, Remote), (DASH_PORT, Dash)):
            server = http.server.ThreadingHTTPServer(("0.0.0.0", port), handler)
            server.daemon_threads = True
            threading.Thread(target=server.serve_forever, daemon=True).start()
        ip = local_ip()
        print(f"Remote:    http://{ip}:{REMOTE_PORT}\nDashboard: http://{ip}:{DASH_PORT}")

    def current(self):
        """The page's command, or 0 if it hasn't sent one for 0.5 s."""
        return self.command if time.monotonic() - self.t_cmd < 0.5 else np.zeros(3)

    def publish(self, snap):
        with self.snap_cv:
            self.snapshot = snap
            self.snap_cv.notify_all()


def r(v, d=3):
    return None if v is None else [round(float(x), d) for x in v]


##
# Main
##

def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("policy", nargs="?", help="exported .npz (export_policy.py)")
    parser.add_argument("--dry-run", action="store_true", help="no torque: just print obs and actions")
    parser.add_argument("--calibrate-imu", action="store_true", help="measure how the IMU is mounted")
    parser.add_argument("--scale", type=float, default=1.0,
                        help="multiply the policy's joint offsets (e.g. 0.5 for a gentle first try)")
    parser.add_argument("--dt", type=float,
                        help="policy step in seconds, if the .npz doesn't say (0.01 for runs since dec2, 0.02 before)")
    args = parser.parse_args()

    port = open_port()
    if not hasattr(port, "imu"):
        sys.exit("No IMU (pi_imu.py couldn't read it).")
    time.sleep(0.3)
    if args.calibrate_imu:
        calibrate_imu(port)
        return
    if not args.policy:
        sys.exit("Give the exported .npz (see --help).")

    policy = NumpyPolicy(args.policy)
    meta = policy.meta
    if meta["joints"] != NAMES:
        sys.exit(f"Joint order differs: policy {meta['joints']} vs servos {NAMES}")
    actor_input = ActorInput(meta["layout"])
    action_scale = meta["action_scale"]
    # Run at the step the policy was trained with (re-export with export_policy.py to store it).
    policy_dt = args.dt or meta.get("policy_dt")
    if policy_dt is None:
        policy_dt = POLICY_DT
        print(f"WARNING: this .npz doesn't store its policy step: assuming {policy_dt * 1000:.0f} ms. Runs since "
              "dec2 were trained at 10 ms: re-export it or pass --dt 0.01.")
    print(f"Policy step: {policy_dt * 1000:.0f} ms ({1 / policy_dt:.0f} Hz)")
    print(f"Policy {meta['checkpoint']}: inputs " + ", ".join(
        f"{n} x{h}" if h > 1 else n for n, _, h in meta["layout"]))
    web = Web()
    if start_gamepad:
        start_gamepad(web, MAX_CMD)
    rot = load_imu_rotation()

    for attempt in range(10):
        print("Keep the robot still: measuring the gyro bias (1 s)...")
        time.sleep(1.2)
        recent = [s for s in list(port.imu)[-200:] if s["ok"]]
        if len(recent) < 100:
            sys.exit("No IMU data.")
        gyros = np.array([rot @ np.array(s["gyro"]) for s in recent])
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

    def tilt_of(g):
        return math.degrees(math.acos(max(-1.0, min(1.0, -g[2]))))

    def publish(st=None, w=None, g=None, target=None, command=np.zeros(3), loop_ms=None, missed_total=0):
        ok = st is not None and all(st[n] for n in NAMES)
        web.publish({
            "state": web.state, "tilt": None if g is None else round(tilt_of(g), 1),
            "gyro": r(w), "grav": r(g), "cmd": r(command, 2),
            "q": [round(st[n]["angle"], 1) for n in NAMES] if ok else None,
            "dq": [round(st[n]["speed"], 2) for n in NAMES] if ok else None,
            "amps_j": [round(st[n]["current"], 2) for n in NAMES] if ok else None,
            "volts_j": [st[n]["volts"] for n in NAMES] if ok else None,
            "temp_j": [st[n]["temp"] for n in NAMES] if ok else None,
            "volts": min(st[n]["volts"] for n in NAMES) if ok else None,
            "amps": round(sum(st[n]["current"] for n in NAMES), 2) if ok else None,
            "temp": max(st[n]["temp"] for n in NAMES) if ok else None,
            "target": r(target, 1), "loop_ms": loop_ms, "missed": missed_total})

    def idle_tick():
        """While not running: keep the gravity filter and the dashboard current."""
        g = grav.update(list(port.imu))
        s = list(port.imu)[-1]
        w = rot @ np.array(s["gyro"]) - bias
        try:
            st = read_state(port)
        except Exception:
            st = None
        publish(st, w, g)
        return g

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
                web.start.set()  # Enter = Start / Resume
            else:
                commands.put(line)
    threading.Thread(target=read_terminal, daemon=True).start()

    def wait_for_start(state):
        """Limp (or holding the pose) until Start / Resume (page) or Enter."""
        web.state = state
        web.start.clear()
        web.stop.clear()
        print(f"{state}: press Start/Resume on the page or Enter here (Ctrl+C quits)")
        upright_since, warned = None, False
        while True:
            g = idle_tick()
            tilt = tilt_of(g)
            upright_since = (upright_since or time.monotonic()) if tilt < 10.0 else None
            if web.start.is_set():
                if upright_since and time.monotonic() - upright_since > 0.5:
                    break
                web.state = f"hold it upright first (tilt {tilt:.0f} deg)"
                if not warned:
                    print(f"Not upright (tilt {tilt:.0f} deg): hold it upright, it starts by itself")
                    warned = True
            time.sleep(0.04)
        web.stop.clear()

    typed = None
    last_action = np.zeros(6)
    os.makedirs(os.path.expanduser("~/servo_logs"), exist_ok=True)
    name = os.path.splitext(meta["checkpoint"])[0]
    log_path = os.path.expanduser(time.strftime(f"~/servo_logs/policy_%Y-%m-%d_%H-%M-%S_{name}.csv"))
    log_file = open(log_path, "w", newline="")
    log = csv.writer(log_file)
    log.writerow(["t", *(f"in_{i}" for i in range(sum(d * h for _, d, h in meta["layout"]))),
                  *(f"action_{n}" for n in NAMES), *(f"target_{n}" for n in NAMES),
                  "volts_min", "amps_total", "segment", "loop_ms", "missing"])
    # Second log, same columns as servo_web.py's sine logs, so scripts/actuator_replay.py and
    # the same plots work on it: one row per policy step with the target sent (cmd_*, degrees,
    # at t_cmd) and the angle measured just before it (meas_*, at t_read), plus speed, current,
    # torque, temperature and the IMU. A servo that missed its reply has empty meas/speed/...
    servo_path = log_path[:-4] + "_servo.csv"
    servo_file = open(servo_path, "w", newline="")
    servo_log = csv.writer(servo_file)
    servo_log.writerow(["t_cmd", "t_read", *(f"cmd_{n}" for n in NAMES), *(f"meas_{n}" for n in NAMES), "volts",
                        *(f"{k}_{n}" for n in NAMES for k in ("speed", "current", "torque", "temp")),
                        "imu_t", "gyro_x", "gyro_y", "gyro_z", "accel_x", "accel_y", "accel_z"])
    n_rows = 0
    t_start = next_tick = time.monotonic()
    tick = 0
    missed = {n: 0 for n in NAMES}
    missing_run, last_good = {n: 0 for n in NAMES}, {}
    segment = 0
    at_limit = 0
    last_imu_seq = -1

    def pause(reason):
        nonlocal last_action, next_tick, segment
        torque_off(port)
        print(f"Paused ({reason}): limp.")
        log_file.flush()
        wait_for_start(f"paused ({reason})")
        print("Resuming: standing up in 1 s...")
        stand_up(1.0)
        last_action = np.zeros(6)
        actor_input.reset()
        segment += 1
        web.state = "running"
        next_tick = time.monotonic()

    try:
        print("Dry run: torque stays OFF." if args.dry_run else "Torque on, moving to the standing pose over 1 s...")
        stand_up(1.0)
        wait_for_start("ready")
        web.state = "running"
        t_start = next_tick = time.monotonic()
        while True:
            t_loop = time.monotonic()
            if web.stop.is_set():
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
            command = typed if typed is not None else web.current()
            st = read_state(port)
            t_read = time.monotonic() - t_start
            # A servo that misses a reply: use its last reading for up to 5 steps (100 ms), then pause.
            missing = [n for n in NAMES if st[n] is None]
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
                pause(f"lost servo replies: {gone}")
                continue
            imu = list(port.imu)
            g = grav.update(imu)
            # Gyro: mean of the IMU samples since the last step (~4 at 200 Hz).
            fresh = [x for x in imu[-8:] if x["seq"] > last_imu_seq and x["ok"]] or imu[-1:]
            last_imu_seq = imu[-1]["seq"]
            w = rot @ np.mean([x["gyro"] for x in fresh], axis=0) - bias
            tilt = tilt_of(g)
            if tilt > MAX_TILT:
                pause(f"tilt {tilt:.0f} deg")
                continue
            q = np.radians([st[n]["angle"] for n in NAMES])
            dq = np.array([st[n]["speed"] for n in NAMES])
            actor = actor_input({"base_ang_vel": w, "projected_gravity": g, "joint_pos": q,
                                 "joint_vel": dq, "actions": last_action, "command": command})
            action = policy(actor).astype(np.float64)
            last_action = action
            target = np.degrees(action_scale * action * args.scale)
            over = any(not (TARGET_LIMITS[n.split("_")[0]][0] <= a <= TARGET_LIMITS[n.split("_")[0]][1])
                       for n, a in zip(NAMES, target))
            at_limit = at_limit + 1 if over else 0
            if at_limit >= 10:
                at_limit = 0
                pause("targets at the joint limits (fallen?)")
                continue
            if not args.dry_run:
                sync_write_targets(port, target)
            t = t_cmd = time.monotonic() - t_start
            loop_ms = round((time.monotonic() - t_loop) * 1000, 1)
            volts = min(st[n]["volts"] for n in NAMES)
            amps = sum(st[n]["current"] for n in NAMES)
            log.writerow([round(t, 4), *actor.round(4), *action.round(4), *target.round(2),
                          volts, round(amps, 3), segment, loop_ms, " ".join(missing)])
            # Servo log row: `st` already holds last-known values for a missed reply; blank those.
            servo_log.writerow([
                round(t_cmd, 4), round(t_read, 4), *target.round(3),
                *("" if n in missing else round(st[n]["angle"], 3) for n in NAMES), volts,
                *[x for n in NAMES for x in (("", "", "", "") if n in missing else
                  (round(st[n]["speed"], 3), round(st[n]["current"], 3), round(st[n]["torque"], 3), st[n]["temp"]))],
                *([round(imu[-1]["t"], 4), *(round(v, 4) for v in (*imu[-1]["gyro"], *imu[-1]["accel"]))]
                  if imu and "t" in imu[-1] else [""] * 7)])
            n_rows += 1
            if n_rows % 25 == 0:
                log_file.flush()
                servo_file.flush()
            if tick % 2 == 0:  # dashboard at 25 Hz
                publish(st, w, g, target, command, loop_ms, sum(missed.values()))
            if args.dry_run or tick % 25 == 0:
                print(f"t {t:6.2f}  tilt {tilt:4.1f}  {volts:.1f} V {amps:4.1f} A  loop {loop_ms:4.1f} ms  "
                      f"q {np.degrees(q).round(0)}  target {target.round(0)}")
            tick += 1
            next_tick += policy_dt
            if time.monotonic() > next_tick:
                next_tick = time.monotonic()  # late: don't catch up with a double step
            time.sleep(max(next_tick - time.monotonic(), 0))
    except KeyboardInterrupt:
        pass
    finally:
        log_file.close()
        servo_file.close()
        print("Logged", n_rows, "steps to", log_path)
        print("Servo log (cmd vs measured, for actuator_replay.py):", servo_path)
        try:
            torque_off(port)
            print("Limp.")
        except Exception as e:
            print(f"Couldn't switch torque off ({e})!")
        web.state = "stopped (limp)"
        print("Missed servo replies:", missed, f"(of {n_rows} steps)")


if __name__ == "__main__":
    main()
