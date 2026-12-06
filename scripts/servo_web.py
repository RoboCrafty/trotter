"""Move the real robot's joints from a web page: one slider per joint.

    python scripts/servo_web.py      # opens http://localhost:8001

Starts limp. "Torque on" holds the joints where they are (no jump), then the
sliders and pose buttons move them, slowly (~25 deg/s), or as fast as the
servos can with "Fast" ticked (no speed or acceleration limit). The sliders use the
simulation's joint limits; angles are in the simulation's convention (the
calibration in servo_angles.py does the conversion).

Sine waves: every joint swings around its slider angle, with its own
amplitude and phase, at one shared frequency (fade in over 1 s, out over
0.5 s). The plot shows target vs measured angle of one joint over the last
3 s: at higher frequencies the measured curve lags and shrinks, which is the
servo's real response (useful later for matching the simulation's servo model).

Every sine run is logged to ~/servo_logs/sine_<time>.csv (also downloadable
from the page): per tick, the time the targets were sent, the time the
angles were read, the 6 commanded and 6 measured angles [deg], the
supply voltage, then speed, current, torque and temperature of every joint, then
(through the ESP32) the latest IMU sample: ESP time [s], gyro [rad/s], accel [m/s^2]. scripts/actuator_replay.py replays such a log in the
simulation, to compare the simulated servos with the real ones.

Works with the servo driver on USB, or through the ESP32 bridge
(firmware/esp32_bridge, found automatically): then the page also plots the
IMU live (gyro and accelerometer, tilt from gravity).
"""

import collections
import csv
import http.server
import json
import math
import os
import threading
import time
import urllib.parse
import webbrowser

from servo_angles import JOINTS, TORQUE_ENABLE, open_port, read_angles, read_reply, read_state, send, torque_off, write_reg

# Slider range per joint [deg]: the simulation's limits (the thighs have none).
LIMITS = {"thigh": (-180.0, 180.0), "hip": (-50.0, 50.0), "knee": (-112.5, 67.5)}
POSES = {
    "zero": {name: 0.0 for name in JOINTS},
    # What the best policy (payload_front 4000) holds when standing still.
    "policy stand": {"thigh_left": 2.1, "hip_left": -1.9, "knee_left": -0.4,
                     "thigh_right": 1.9, "hip_right": 0.8, "knee_right": 0.1},
}
SLOW = {"accel": 20, "speed": 300}  # servo units: x100 steps/s^2, steps/s (300 ~ 26 deg/s)
FAST = {"accel": 0, "speed": 0}     # 0 = no limit
GOAL_POSITION, ACCEL_REG, PRESENT_LOAD, PRESENT_VOLTAGE = 42, 41, 60, 62  # register addresses
SINE_RATE = 100  # Hz, how often the sine targets are sent (a 6-servo read takes ~2 ms)
limits = dict(SLOW)

port = open_port()
lock = threading.Lock()  # one request on the servo bus at a time
targets = {name: 0.0 for name in JOINTS}  # slider angles [deg]
sine = {"running": False, "stop": False, "freq": 1.0,
        "amp": {name: 10.0 for name in JOINTS}, "phase": {name: 0.0 for name in JOINTS}}
history = collections.deque(maxlen=3 * SINE_RATE)  # (time, target angles, measured angles)
measured = {}  # latest angles read by the sine thread
state = {}  # latest full servo state read by the sine thread
LOG_DIR = os.path.expanduser("~/servo_logs")
last_log = [None]  # path of the latest sine log
lowest_volts = [None]  # lowest supply voltage the sine thread saw since the last poll


def to_count(name, angle):
    joint = JOINTS[name]
    lo, hi = LIMITS[name.split("_")[0]]
    angle = min(max(angle, lo), hi)
    count = round(2048 + joint["sign"] * (angle - joint["ref"]) * 4096 / 360)
    return min(max(count, 0), 4095)


def move(name, angle):
    count, speed = to_count(name, angle), limits["speed"]
    # Goal position, time (0: use speed), speed: 2 bytes each, low byte first.
    send(port, joint_id(name), 0x03, [GOAL_POSITION, count & 0xFF, count >> 8, 0, 0, speed & 0xFF, speed >> 8])
    read_reply(port)


def move_all(angles):
    """All joints at once, no speed limit: one "sync write" packet, no reply."""
    params = [GOAL_POSITION, 6]  # start address, bytes per servo
    for name, angle in angles.items():
        count = to_count(name, angle)
        params += [joint_id(name), count & 0xFF, count >> 8, 0, 0, 0, 0]
    send(port, 0xFE, 0x83, params)  # 0xFE = broadcast ID


def joint_id(name):
    return JOINTS[name]["id"]


def torque_on():
    """Hold every joint where it is now, then switch on: no sudden jump."""
    for name, angle in read_angles(port).items():
        if angle is not None:
            targets[name] = angle
            write_reg(port, joint_id(name), ACCEL_REG, limits["accel"])
            move(name, angle)
            write_reg(port, joint_id(name), TORQUE_ENABLE, 1)


def set_accel(accel):
    for name in JOINTS:
        write_reg(port, joint_id(name), ACCEL_REG, accel)




def run_sine():
    """Sine targets at SINE_RATE until stopped. Phase is accumulated, so the
    frequency can change mid-swing without a jump."""
    with lock:
        set_accel(0)
    phase, fade, start = 0.0, 0.0, time.monotonic()
    history.clear()
    rows = []
    next_tick = start
    try:  # save the log even if the run dies (cable pulled, ...)
        while True:
            dt = 1 / SINE_RATE
            fade = max(fade - dt / 0.5, 0.0) if sine["stop"] else min(fade + dt / 1.0, 1.0)
            if sine["stop"] and fade == 0.0:
                break
            phase += 2 * math.pi * sine["freq"] * dt
            goal = {n: targets[n] + fade * sine["amp"][n] * math.sin(phase + math.radians(sine["phase"][n]))
                    for n in JOINTS}
            with lock:
                t_cmd = time.monotonic() - start
                move_all(goal)
                st = read_state(port)
                t_read = time.monotonic() - start
            state.update(st)
            measured.update({n: s["angle"] for n, s in st.items() if s})
            imu = port.imu[-1] if getattr(port, "imu", None) else None  # latest IMU sample (ESP32 bridge or the Pi's I2C)
            good = [s for s in st.values() if s]
            volts = min(s["volts"] for s in good) if good else None
            rows.append([round(t_cmd, 4), round(t_read, 4), *(round(goal[n], 3) for n in JOINTS),
                         *("" if measured.get(n) is None else round(measured[n], 3) for n in JOINTS), volts,
                         *[x for n in JOINTS for x in (("", "", "", "") if not st.get(n) else
                           (round(st[n]["speed"], 3), round(st[n]["current"], 3), round(st[n]["torque"], 3), st[n]["temp"]))],
                         *([round(imu["t"], 4), *(round(v, 4) for v in imu["gyro"] + imu["accel"])] if imu else [""] * 7)])
            if volts is not None and (lowest_volts[0] is None or volts < lowest_volts[0]):
                lowest_volts[0] = volts
            history.append((time.monotonic() - start, goal, dict(measured)))
            next_tick += dt
            time.sleep(max(next_tick - time.monotonic(), 0))
        with lock:
            move_all(targets)
            set_accel(limits["accel"])
    finally:
        save_log(rows)
        sine["running"] = sine["stop"] = False


def save_log(rows):
    os.makedirs(LOG_DIR, exist_ok=True)
    path = os.path.join(LOG_DIR, time.strftime("sine_%Y-%m-%d_%H-%M-%S.csv"))
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["t_cmd", "t_read", *(f"cmd_{n}" for n in JOINTS), *(f"meas_{n}" for n in JOINTS), "volts",
                         *(f"{k}_{n}" for n in JOINTS for k in ("speed", "current", "torque", "temp")),
                         "imu_t", "gyro_x", "gyro_y", "gyro_z", "accel_x", "accel_y", "accel_z"])
        writer.writerows(rows)
    last_log[0] = path
    print(f"Logged {len(rows)} samples to {path}")


PAGE = """<!doctype html><html><head><style>
body { font: 14px -apple-system, sans-serif; max-width: 1100px; margin: 20px auto; color: #222 }
button { padding: 4px 10px; margin: 2px; border: 1px solid #bbb; border-radius: 6px; background: #f7f7f7; cursor: pointer }
table { border-collapse: collapse; margin: 8px 0 }
th, td { padding: 3px 8px; text-align: right; font-variant-numeric: tabular-nums }
th { color: #888; font-weight: normal; border-bottom: 1px solid #ddd }
td:first-child, th:first-child { text-align: left }
.bar { display: flex; gap: 18px; align-items: center; flex-wrap: wrap }
.big { font-size: 20px; font-weight: 600 }
.hot { color: #d00 }
</style></head><body>
<div class="bar">
<span><button onclick="cmd('torque_on')">Torque on</button><button onclick="cmd('torque_off')">Torque off</button>
<label><input type="checkbox" onchange="cmd('fast?on=' + (this.checked ? 1 : 0))"> Fast</label></span>
<span>supply <span id="volts" class="big">-</span> (lowest <b id="vmin">-</b>)</span>
<span>total current <span id="amps" class="big">-</span></span>
<span>POSES_BUTTONS</span>
</div>
<table><tr><th>joint</th><th>target</th><th></th><th>angle °</th><th>speed rad/s</th><th>current A</th>
<th>torque N·m</th><th>load %</th><th>temp °C</th><th>volts</th></tr>ROWS</table>
<p style="color:#888">Slider = target (the sine's center). Torque = current × the servo's torque constant;
red: temp ≥ 60 °C or volts &lt; 6.5. Everything only moves while torque is on.</p>
<h3>Sine waves</h3>
<button id="go" onclick="toggleSine()" style="font-size:18px">Start</button> &nbsp;
frequency <input id="freq" type="number" value="1" step="0.1" min="0.1" max="10" style="width:60px" onchange="sendSine()"> Hz
<button onclick="scaleFreq(0.5)">/2</button><button onclick="scaleFreq(2)">x2</button> &nbsp;
amplitudes <button onclick="scaleAmp(0.5)">/2</button><button onclick="scaleAmp(2)">x2</button> &nbsp;
presets: <button onclick="preset('together')">all together</button>
<button onclick="preset('walk')">air walk</button>
<button onclick="preset('sway')">hip sway</button>
<button onclick="preset('wave')">wave</button>
<table>SINE_ROWS</table>
<p>Each run is logged (commanded and measured angle, speed, current, torque and temperature of every joint, supply voltage):
<a href="/log.csv">download the last log</a></p>
<p>plot: <select id="plotj">PLOT_OPTIONS</select>
<span style="color:#e33">target</span> / <span style="color:#36f">measured</span>, last 3 s</p>
<canvas id="plot" width="880" height="220" style="background:#f6f6f6"></canvas>
<div id="imu" style="display:none">
<h3>IMU <span style="font-weight:normal;color:#888">(200 Hz, last 5 s, chip axes)</span></h3>
<div class="bar"><span>tilt from gravity: roll <span id="roll" class="big">-</span> pitch <span id="pitch" class="big">-</span></span>
<span>|accel| <b id="anorm">-</b></span><span>temp <b id="itemp">-</b></span><span id="istat"></span></div>
<p><span style="color:#e33">x</span> / <span style="color:#2a2">y</span> / <span style="color:#36f">z</span> &nbsp;
gyro [rad/s]: <span id="gnum"></span></p>
<canvas id="gyro" width="880" height="160" style="background:#f6f6f6"></canvas>
<p>accel [m/s²]: <span id="anum"></span></p>
<canvas id="accel" width="880" height="160" style="background:#f6f6f6"></canvas>
</div>
<script>
const joints = JOINT_NAMES;
let running = false, vmin = Infinity;  // vmin: lowest supply voltage since the page opened
const $ = id => document.getElementById(id);
function cmd(path) { fetch("/" + path); }
function set(name, value) {
  $("t_" + name).textContent = (+value).toFixed(1);
  fetch(`/set?${name}=${value}`);
}
function pose(p) {
  for (const [name, value] of Object.entries(p)) { $("s_" + name).value = value; $("t_" + name).textContent = value.toFixed(1); }
  fetch("/set?" + new URLSearchParams(p));
}
function sendSine() {
  const q = new URLSearchParams({freq: $("freq").value});
  for (const j of joints) { q.set("amp_" + j, $("a_" + j).value); q.set("phase_" + j, $("p_" + j).value); }
  fetch("/sine?" + q);
}
function toggleSine() {
  running = !running;
  sendSine();
  fetch("/sine?run=" + (running ? 1 : 0));
  $("go").textContent = running ? "Stop" : "Start";
}
function scaleFreq(k) { $("freq").value = Math.min(10, Math.max(0.1, $("freq").value * k)).toFixed(2); sendSine(); }
function scaleAmp(k) { for (const j of joints) $("a_" + j).value = ($("a_" + j).value * k).toFixed(1); sendSine(); }
function preset(name) {
  // [amplitude, phase] per joint, in simulation order: thigh, hip, knee (left, then right)
  const p = {
    together: [[10, 0], [10, 0], [10, 0], [10, 0], [10, 0], [10, 0]],
    // Legs in opposite phase; each knee bends a quarter cycle after its thigh.
    walk: [[20, 0], [0, 0], [20, -90], [20, 180], [0, 0], [20, 90]],
    // Both legs swing to the same side (left hip + is outward, right hip - is outward).
    sway: [[0, 0], [10, 0], [0, 0], [0, 0], [10, 0], [0, 0]],
    wave: [[10, 0], [10, 60], [10, 120], [10, 180], [10, 240], [10, 300]],
  }[name];
  joints.forEach((j, i) => { $("a_" + j).value = p[i][0]; $("p_" + j).value = p[i][1]; });
  sendSine();
}
function draw(hist, j) {
  const c = $("plot"), g = c.getContext("2d");
  g.clearRect(0, 0, c.width, c.height);
  if (hist.length < 2) return;
  const vals = hist.flatMap(h => [h[1], h[2]]).filter(v => v !== null);
  let lo = Math.min(...vals), hi = Math.max(...vals);
  if (hi - lo < 2) { lo -= 1; hi += 1; }
  const t0 = hist[0][0], t1 = hist[hist.length - 1][0];
  const x = t => (t - t0) / Math.max(t1 - t0, 1e-3) * c.width;
  const y = v => c.height - 10 - (v - lo) / (hi - lo) * (c.height - 20);
  [[1, "#e33"], [2, "#36f"]].forEach(([k, color]) => {
    g.strokeStyle = color; g.lineWidth = 2; g.beginPath();
    for (const h of hist) if (h[k] !== null) g.lineTo(x(h[0]), y(h[k]));
    g.stroke();
  });
  g.fillStyle = "#333"; g.fillText(`${hi.toFixed(1)} deg`, 4, 12); g.fillText(`${lo.toFixed(1)} deg`, 4, c.height - 2);
}
async function poll() {
  const j = $("plotj").value;
  const r = await (await fetch("/angles?plot=" + j)).json();
  let amps = 0, volts = Infinity;
  for (const name of joints) {
    const s = r.state[name];
    const cells = {angle: [1], speed: [2], current: [2], torque: [2], load: [0], temp: [0], volts: [1]};
    for (const [k, [digits]] of Object.entries(cells)) {
      const el = $(k + "_" + name);
      el.textContent = s ? s[k].toFixed(digits) : (k === "angle" ? "no reply" : "-");
      el.className = s && ((k === "temp" && s.temp >= 60) || (k === "volts" && s.volts < 6.5)) ? "hot" : "";
    }
    if (s) { amps += s.current; volts = Math.min(volts, s.volts); }
  }
  if (volts !== Infinity) {
    vmin = Math.min(vmin, volts, r.vmin ?? Infinity);
    $("volts").textContent = volts.toFixed(1) + " V";
    $("volts").className = "big" + (volts < 6.5 ? " hot" : "");
    $("vmin").textContent = vmin.toFixed(1) + " V";
  }
  $("amps").textContent = amps.toFixed(2) + " A";
  draw(r.history, j);
  setTimeout(poll, 150);
}
poll();
let imu = [], imuSeq = -1;
function drawImu(id, key, minRange) {
  const c = $(id), g = c.getContext("2d");
  g.clearRect(0, 0, c.width, c.height);
  if (imu.length < 2) return;
  let lo = Infinity, hi = -Infinity;
  for (const s of imu) for (const v of s[key]) { lo = Math.min(lo, v); hi = Math.max(hi, v); }
  const mid = (lo + hi) / 2, half = Math.max((hi - lo) / 2, minRange) * 1.1;
  lo = mid - half; hi = mid + half;
  const t1 = imu[imu.length - 1].t, x = t => c.width - (t1 - t) / 5 * c.width;
  const y = v => c.height - (v - lo) / (hi - lo) * c.height;
  g.strokeStyle = "#ccc"; g.beginPath(); g.moveTo(0, y(0)); g.lineTo(c.width, y(0)); g.stroke();
  ["#e33", "#2a2", "#36f"].forEach((color, k) => {
    g.strokeStyle = color; g.lineWidth = 1.5; g.beginPath();
    for (const s of imu) g.lineTo(x(s.t), y(s[key][k]));
    g.stroke();
  });
  g.fillStyle = "#333"; g.fillText(hi.toFixed(2), 4, 12); g.fillText(lo.toFixed(2), 4, c.height - 3);
}
async function pollImu() {
  const r = await (await fetch("/imu?since=" + imuSeq)).json();
  if (r.available) {
    $("imu").style.display = "";
    if (r.samples.length && r.samples[0].seq < imuSeq - 1000) imu = [];  // ESP restarted
    imu.push(...r.samples);
    if (imu.length) {
      imuSeq = imu[imu.length - 1].seq;
      const t1 = imu[imu.length - 1].t;
      imu = imu.filter(s => s.t > t1 - 5);
      const s = imu[imu.length - 1], [ax, ay, az] = s.accel;
      const f = v => v.map(a => a.toFixed(2).padStart(6)).join("  ");
      $("gnum").textContent = f(s.gyro); $("anum").textContent = f(s.accel);
      $("roll").textContent = (Math.atan2(ay, az) * 180 / Math.PI).toFixed(1) + "°";
      $("pitch").textContent = (Math.atan2(-ax, Math.hypot(ay, az)) * 180 / Math.PI).toFixed(1) + "°";
      $("anorm").textContent = Math.hypot(ax, ay, az).toFixed(2);
      $("itemp").textContent = s.temp.toFixed(1) + " °C";
      $("istat").textContent = s.ok ? "" : "IMU not answering (wiring?)";
      $("istat").className = s.ok ? "" : "hot";
      drawImu("gyro", "gyro", 0.2); drawImu("accel", "accel", 1.0);
    }
  }
  setTimeout(pollImu, 50);
}
pollImu();
</script></body></html>"""


def page():
    rows = sine_rows = ""
    for name in JOINTS:
        lo, hi = LIMITS[name.split("_")[0]]
        rows += (f'<tr><td>{name}</td><td><b id="t_{name}">0.0</b></td>'
                 f'<td><input type="range" id="s_{name}" min="{lo}" max="{hi}" step="0.5" value="0" '
                 f'style="width:260px" oninput="set(\'{name}\', this.value)"></td>'
                 + "".join(f'<td id="{k}_{name}">-</td>' for k in
                           ("angle", "speed", "current", "torque", "load", "temp", "volts")) + '</tr>')
        sine_rows += (f'<tr><td>{name}</td><td>amplitude <input id="a_{name}" type="number" value="10" step="1" '
                      f'min="0" max="90" style="width:60px" onchange="sendSine()"> deg</td>'
                      f'<td>phase <input id="p_{name}" type="number" value="0" step="15" '
                      f'style="width:60px" onchange="sendSine()"> deg</td></tr>')
    buttons = " ".join(f"<button onclick='pose({json.dumps(p)})'>Pose: {label}</button>" for label, p in POSES.items())
    options = "".join(f"<option>{name}</option>" for name in JOINTS)
    return (PAGE.replace("ROWS", rows, 1).replace("SINE_ROWS", sine_rows).replace("POSES_BUTTONS", buttons)
            .replace("PLOT_OPTIONS", options).replace("JOINT_NAMES", json.dumps(list(JOINTS)))).encode()


class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        url = urllib.parse.urlparse(self.path)
        query = dict(urllib.parse.parse_qsl(url.query))
        body = b"ok"
        if url.path == "/":
            body = page()
        elif url.path == "/log.csv":
            if last_log[0] is None:
                body = b"No sine run logged yet."
            else:
                with open(last_log[0], "rb") as f:
                    body = f.read()
        elif url.path == "/angles":
            with lock:
                st = dict(state) if sine["running"] else read_state(port)
                vmin = lowest_volts[0]
                lowest_volts[0] = None
            j = query.get("plot")
            plot = [(t, goal[j], meas.get(j)) for t, goal, meas in list(history)] if j in JOINTS else []
            body = json.dumps({"state": st, "vmin": vmin, "history": plot}).encode()
        elif url.path == "/imu":  # IMU samples newer than `since` (ESP32 bridge or the Pi's I2C)
            samples = list(getattr(port, "imu", []))
            since = int(query.get("since", -1))
            new = [x for x in samples if x["seq"] > since][-1000:]
            body = json.dumps({"available": hasattr(port, "imu"), "samples": new}).encode()
        elif url.path == "/set":
            for name, value in query.items():
                if name in JOINTS:
                    targets[name] = float(value)
                    if not sine["running"]:  # while running, the sine thread moves them
                        with lock:
                            move(name, float(value))
        elif url.path == "/sine":
            if "freq" in query:
                sine["freq"] = min(max(float(query["freq"]), 0.1), 10.0)
            for name in JOINTS:
                sine["amp"][name] = float(query.get("amp_" + name, sine["amp"][name]))
                sine["phase"][name] = float(query.get("phase_" + name, sine["phase"][name]))
            if query.get("run") == "1" and not sine["running"]:
                sine["running"], sine["stop"] = True, False
                threading.Thread(target=run_sine, daemon=True).start()
            elif query.get("run") == "0":
                sine["stop"] = True
        elif url.path == "/torque_on":
            with lock:
                torque_on()
        elif url.path == "/fast":
            limits.update(FAST if query.get("on") == "1" else SLOW)
            with lock:
                set_accel(limits["accel"])
        elif url.path == "/torque_off":
            sine["stop"] = True
            with lock:
                torque_off(port)
        self.send_response(200)
        if url.path == "/log.csv" and last_log[0] is not None:  # save as a file, not show
            self.send_header("Content-Disposition", f'attachment; filename="{os.path.basename(last_log[0])}"')
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass  # don't print every request


torque_off(port)
print("Open http://localhost:8001, or http://<this computer>:8001 from another one (Ctrl+C to quit)")
webbrowser.open("http://localhost:8001")
http.server.ThreadingHTTPServer(("0.0.0.0", 8001), Handler).serve_forever()
