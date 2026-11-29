"""Laptop side of the ESP32 bridge (firmware/esp32_bridge).

The ESP runs its own 200 Hz loop: each tick it sync-writes the newest
targets, sync-reads all six servos, reads the IMU and pushes the lot here.

EspPort behaves like the pyserial port the servo scripts use (write, read,
reset_input_buffer), so servo_angles.py, servo_web.py etc. work unchanged
(servo_angles.open_port() returns an EspPort when it finds the ESP):
- a sync write (targets) goes to the ESP's next tick, fire and forget;
- any other Feetech packet is sent between ticks and its reply comes back
  for read();
- servo_angles.read_state() / read_angles() use the streamed state instead
  of asking the bus (`port.states`, newest last: seq, t [s, ESP clock],
  syncw (count of target packets applied), tick_us, servos {id: 15 raw bytes
  of registers 56-70}).
`port.imu` holds the IMU samples as dicts (seq, t, ok, temp [C],
gyro [rad/s], accel [m/s^2], in the IMU chip's axes).

A heartbeat thread pings the ESP every 0.2 s; if the laptop goes silent for
1 s (script killed, cable out) the ESP switches all servos limp.
"""

import collections
import struct
import threading
import time

import serial

F_RAW, F_PING, F_HELLO, F_STATE, F_SYNCW = 1, 3, 4, 5, 6
ACCEL_SCALE = 0.488e-3 * 9.81           # LSB -> m/s^2 (+-16 g)
GYRO_SCALE = 35e-3 * 3.14159265 / 180   # LSB -> rad/s (+-1000 dps)


def frame(ftype, payload=b""):
    s = ~(ftype + len(payload) + sum(payload)) & 0xFF
    return bytes([0xA5, 0x5A, ftype, len(payload)]) + bytes(payload) + bytes([s])


class EspPort:
    def __init__(self, path, timeout=0.05):
        self.ser = serial.Serial()
        self.ser.port, self.ser.baudrate, self.ser.timeout = path, 1_000_000, 0.01
        self.ser.dtr = self.ser.rts = False  # don't reset the ESP on open
        self.ser.open()
        self.timeout = timeout
        self.rx = bytearray()
        self.cv = threading.Condition()
        self.imu = collections.deque(maxlen=2000)  # ~10 s at 200 Hz
        self.states = collections.deque(maxlen=2000)
        self.hello = None
        self.write_lock = threading.Lock()
        self.alive = True
        threading.Thread(target=self._reader, daemon=True).start()
        threading.Thread(target=self._heartbeat, daemon=True).start()

    # --- pyserial-like interface for the Feetech code ---
    def write(self, data):
        sync_write = len(data) > 4 and data[2] == 0xFE and data[4] == 0x83
        with self.write_lock:
            self.ser.write(frame(F_SYNCW if sync_write else F_RAW, data))

    def read(self, n):
        deadline = time.monotonic() + self.timeout
        with self.cv:
            while len(self.rx) < n:
                left = deadline - time.monotonic()
                if left <= 0:
                    break
                self.cv.wait(left)
            out = bytes(self.rx[:n])
            del self.rx[:n]
        return out

    def reset_input_buffer(self):
        with self.cv:
            self.rx.clear()

    def close(self):
        self.alive = False
        self.ser.close()

    # --- background threads ---
    def _heartbeat(self):
        while self.alive:
            try:
                with self.write_lock:
                    self.ser.write(frame(F_PING))
            except (serial.SerialException, OSError):
                print("ESP USB link lost (the ESP switches the servos limp after 1 s)")
                self.alive = False
                return
            time.sleep(0.2)

    def _reader(self):
        buf = bytearray()
        while self.alive:
            try:
                buf += self.ser.read(max(1, self.ser.in_waiting))
            except (serial.SerialException, OSError):
                break
            while True:
                i = buf.find(b"\xa5\x5a")
                if i < 0:
                    del buf[:-1]
                    break
                del buf[:i]
                if len(buf) < 5 or len(buf) < 5 + buf[3]:
                    break
                ftype, n = buf[2], buf[3]
                payload = bytes(buf[4:4 + n])
                if (~(ftype + n + sum(payload)) & 0xFF) != buf[4 + n]:
                    del buf[:2]  # not a real frame start
                    continue
                del buf[:5 + n]
                self._handle(ftype, payload)

    def _handle(self, ftype, payload):
        if ftype == F_RAW:
            with self.cv:
                self.rx += payload
                self.cv.notify_all()
        elif ftype == F_STATE and len(payload) == 120:
            seq, t_us, syncw, tick_us, ok = struct.unpack_from("<IIHHB", payload)
            temp, gx, gy, gz, ax, ay, az = struct.unpack_from("<7h", payload, 13)
            mask = payload[27]
            t = t_us * 1e-6
            self.imu.append({
                "seq": seq, "t": t, "ok": bool(ok), "temp": 25 + temp / 16,
                "gyro": (gx * GYRO_SCALE, gy * GYRO_SCALE, gz * GYRO_SCALE),
                "accel": (ax * ACCEL_SCALE, ay * ACCEL_SCALE, az * ACCEL_SCALE)})
            self.states.append({
                "seq": seq, "t": t, "syncw": syncw, "tick_us": tick_us, "bus_us": payload[118] | payload[119] << 8,
                "servos": {i + 1: payload[28 + 15 * i: 43 + 15 * i] for i in range(6) if mask >> i & 1}})
        elif ftype == F_HELLO:
            self.hello = payload.decode(errors="replace")


def try_open(path, wait=1.5):
    """EspPort on `path` if the bridge firmware answers there, else None."""
    try:
        port = EspPort(path)
    except (serial.SerialException, OSError):
        return None
    deadline = time.monotonic() + wait
    while time.monotonic() < deadline:
        if port.hello:
            return port
        time.sleep(0.02)
    port.close()
    return None


if __name__ == "__main__":  # quick check: python scripts/esp_bridge.py
    import glob
    for path in glob.glob("/dev/cu.usbserial*") + glob.glob("/dev/ttyUSB*"):
        port = try_open(path)
        if port:
            print(path, "->", port.hello)
            time.sleep(2.0)
            s = list(port.states)
            if s:
                rate = (len(s) - 1) / max(s[-1]["t"] - s[0]["t"], 1e-6)
                ticks = sorted(x["tick_us"] for x in s)
                print(f"state: {len(s)} frames, {rate:.1f} Hz, seq gaps {s[-1]['seq'] - s[0]['seq'] + 1 - len(s)}, "
                      f"tick work {ticks[len(ticks) // 2]} us median / {ticks[-1]} max "
                      f"(bus {sorted(x['bus_us'] for x in s)[len(s) // 2]} us), "
                      f"servos answering {sorted(s[-1]['servos'])}")
                print("IMU last:", port.imu[-1])
            port.reset_input_buffer()
            port.write(bytes([0xFF, 0xFF, 1, 2, 1, (~(1 + 2 + 1)) & 0xFF]))  # ping servo 1
            print("servo 1 ping reply:", port.read(6).hex(" "))
            break
    else:
        print("No ESP bridge found.")
