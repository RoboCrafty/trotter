"""Live plots of the robot's IMU in the browser.

Runs ~/imutest on the Pi over SSH (it prints 100 CSV lines per second) and
serves a page at http://localhost:8000 that plots gyro, accel and temperature.
Standard library only:

    python3 scripts/imu_viz.py [user@host]      # default trotter-rpi (your SSH alias)
"""

import http.server
import subprocess
import sys
import threading
import webbrowser

HOST = sys.argv[1] if len(sys.argv) > 1 else "trotter-rpi"
latest = []  # CSV lines not yet sent to the browser
lock = threading.Lock()

PAGE = b"""<!doctype html><html><body style="font:14px monospace;background:#111;color:#ddd">
<div id="now"></div>
<canvas id="gyro" width="1000" height="220"></canvas>
<canvas id="accel" width="1000" height="220"></canvas>
<canvas id="temp" width="1000" height="140"></canvas>
<script>
const N = 500, buf = [];  // last 5 s at 100 Hz
const plots = [
  {id: "gyro", cols: [2, 3, 4], label: "gyro x y z [rad/s]"},
  {id: "accel", cols: [5, 6, 7], label: "accel x y z [m/s^2]"},
  {id: "temp", cols: [1], label: "temperature [C]"},
];
const colors = ["#f55", "#5d5", "#59f"];
function draw(p) {
  const c = document.getElementById(p.id), g = c.getContext("2d");
  g.clearRect(0, 0, c.width, c.height);
  let lo = Infinity, hi = -Infinity;
  for (const r of buf) for (const k of p.cols) { lo = Math.min(lo, r[k]); hi = Math.max(hi, r[k]); }
  if (hi - lo < 0.2) { const m = (hi + lo) / 2; lo = m - 0.1; hi = m + 0.1; }
  const y = v => c.height - 10 - (v - lo) / (hi - lo) * (c.height - 30);
  p.cols.forEach((k, i) => {
    g.strokeStyle = colors[i]; g.beginPath();
    buf.forEach((r, j) => g.lineTo(j * c.width / N, y(r[k])));
    g.stroke();
  });
  g.fillStyle = "#ddd";
  g.fillText(`${p.label}   range ${lo.toFixed(2)} .. ${hi.toFixed(2)}`, 5, 12);
}
async function poll() {
  const text = await (await fetch("/data")).text();
  for (const line of text.split("\\n")) {
    const r = line.split(",").map(Number);
    if (r.length === 8 && !r.some(isNaN)) buf.push(r);
  }
  buf.splice(0, Math.max(0, buf.length - N));
  if (buf.length) {
    const r = buf[buf.length - 1];
    document.getElementById("now").textContent =
      `t ${r[0].toFixed(1)} s | temp ${r[1].toFixed(1)} C | gyro ${r.slice(2, 5).map(v => v.toFixed(2)).join(" ")}` +
      ` | accel ${r.slice(5, 8).map(v => v.toFixed(2)).join(" ")}`;
    plots.forEach(draw);
  }
  setTimeout(poll, 50);
}
poll();
</script></body></html>"""


def read_pi():
    proc = subprocess.Popen(["ssh", HOST, "./imutest"], stdout=subprocess.PIPE, text=True)
    for line in proc.stdout:
        with lock:
            latest.append(line.strip())
    print("SSH stream ended (exit code %s)" % proc.wait())


class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/data":
            with lock:
                body = "\n".join(latest).encode()
                latest.clear()
        else:
            body = PAGE
        self.send_response(200)
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass  # don't print every request


threading.Thread(target=read_pi, daemon=True).start()
webbrowser.open("http://localhost:8000")
http.server.ThreadingHTTPServer(("localhost", 8000), Handler).serve_forever()
