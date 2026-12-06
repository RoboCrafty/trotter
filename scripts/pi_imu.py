"""Read the LSM6DS3 IMU on the Raspberry Pi's I2C bus (pins 3/5, /dev/i2c-1).

Produces the same samples as the ESP32 bridge (esp_bridge.py), same chip
settings (accel 416 Hz +-16 g, gyro 416 Hz +-1000 dps) and the same dict
format, so the scripts work unchanged on either:

    imu = PiImu()        # starts a reader thread, 200 samples per second
    imu.imu[-1]          # {seq, t, ok, temp [C], gyro [rad/s], accel [m/s^2]}

servo_angles.open_port() attaches it as `port.imu` when the servo driver is
on the Pi's UART. Standard library only (no smbus).

    python3 scripts/pi_imu.py    # print the latest sample 5x per second
"""

import collections
import fcntl
import os
import struct
import threading
import time

from esp_bridge import ACCEL_SCALE, GYRO_SCALE

I2C_SLAVE = 0x0703  # ioctl: set the address for the following reads/writes
ADDRESSES = (0x6B, 0x6A)  # depends on the board's SA0 pin
WHO_AM_I = (0x69, 0x6A)  # LSM6DS3, LSM6DS3TR-C


class PiImu:
    def __init__(self, bus=1, rate_hz=200):
        self.fd = os.open(f"/dev/i2c-{bus}", os.O_RDWR)
        self.period = 1.0 / rate_hz
        self.imu = collections.deque(maxlen=2000)  # ~10 s at 200 Hz
        self.addr = self._init()
        if self.addr is None:
            os.close(self.fd)
            raise OSError(f"no LSM6DS3 at {[hex(a) for a in ADDRESSES]} on /dev/i2c-{bus}")
        threading.Thread(target=self._loop, daemon=True).start()

    def _read(self, reg, n):
        os.write(self.fd, bytes([reg]))
        return os.read(self.fd, n)

    def _write(self, reg, value):
        os.write(self.fd, bytes([reg, value]))

    def _init(self):
        for addr in ADDRESSES:
            try:
                fcntl.ioctl(self.fd, I2C_SLAVE, addr)
                if self._read(0x0F, 1)[0] not in WHO_AM_I:
                    continue
                self._write(0x12, 0x44)  # CTRL3_C: block data update, address auto-increment
                self._write(0x10, 0x64)  # CTRL1_XL: accel 416 Hz, +-16 g
                self._write(0x11, 0x68)  # CTRL2_G: gyro 416 Hz, +-1000 dps
                return addr
            except OSError:
                continue
        return None

    def _loop(self):
        seq, t0, next_t, retry_t = 0, time.monotonic(), time.monotonic(), 0.0
        ok = True
        while True:
            now = time.monotonic()
            try:
                if not ok:
                    if now < retry_t:
                        raise OSError
                    retry_t = now + 1.0  # wire came loose, IMU reset...: re-initialise once a second
                    if self._init() is None:
                        raise OSError
                temp, gx, gy, gz, ax, ay, az = struct.unpack("<7h", self._read(0x20, 14))
                ok = True
            except OSError:
                ok, temp, gx, gy, gz, ax, ay, az = False, 0, 0, 0, 0, 0, 0, 0
            self.imu.append({
                "seq": seq, "t": now - t0, "ok": ok, "temp": 25 + temp / 16,
                "gyro": (gx * GYRO_SCALE, gy * GYRO_SCALE, gz * GYRO_SCALE),
                "accel": (ax * ACCEL_SCALE, ay * ACCEL_SCALE, az * ACCEL_SCALE)})
            seq += 1
            next_t += self.period
            delay = next_t - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            else:
                next_t = time.monotonic()  # fell behind: don't try to catch up


if __name__ == "__main__":
    imu = PiImu()
    print(f"LSM6DS3 at {hex(imu.addr)}")
    while True:
        time.sleep(0.2)
        s = imu.imu[-1]
        print(f"ok={s['ok']:d} gyro " + " ".join(f"{v:+6.2f}" for v in s["gyro"])
              + "  accel " + " ".join(f"{v:+6.2f}" for v in s["accel"]) + f"  {s['temp']:.1f} C")
