# ESP32 bridge

Replaces the Raspberry Pi on the robot: reads the IMU (I2C) and drives the
servo bus (UART2), connected to the laptop over USB.

## Board

- ESP32-D0WD-V3 (rev 3.1), 30-pin DevKit V1, 40 MHz crystal
- **MAC: `20:50:0d:29:74:20`** (Wi-Fi station; for ESP-NOW later)
- USB serial on the Mac: `/dev/cu.usbserial-2140` (CH340). Clean at 460800,
  1000000 and 1500000 baud; 921600 is garbled. The bridge uses 1000000.

## Pinout

Header row used (in order along the board edge):

| ESP pin | GPIO | Goes to |
|---|---|---|
| 3V3 | - | IMU VCC |
| GND | - | IMU GND |
| D15 | 15 | IMU SDA |
| D2  | 2  | not connected (see note) |
| D4  | 4  | IMU SCL |
| RX2 | 16 | servo board "RX" pin (= board TX output; straight through, as on the Pi) |
| TX2 | 17 | servo board "TX" pin |

- IMU: LSM6DS3 at 0x6B; its board has its own I2C pull-ups.
- Servo bus: Feetech protocol, 1 Mbaud, servo board in UART mode, ids 1-6
  (mapping in `scripts/servo_angles.py`). The board's TX works at 3.3 V
  logic on GPIO16 directly (verified: all six servos answer).
- SCL was first on D2: GPIO2 also drives the board's blue LED (resistor to
  GND), which holds the line low, so I2C can't work there. Moved to D4.
- Verified 2026-11-28: IMU answers at 0x6B (WHO_AM_I 0x69 = LSM6DS3) on
  SDA=15/SCL=4 at 10 and 100 kHz; all six servos answer on RX2=16/TX2=17.
- A loose IMU ground/SCL wire gives "no device": check the screw terminals.

## Build / flash

```
~/.platformio/penv/bin/pio run -d firmware/esp32_bridge -e bridge -t upload
~/.platformio/penv/bin/pio run -d firmware/esp32_bridge -e probe -t upload   # wiring check
```

`probe` pings the servos and scans the IMU pins (reads only, nothing moves);
output at 115200 baud after a reset.

## Firmware (`src/bridge.cpp`) and laptop side

- The ESP runs its own 200 Hz loop. Every 5 ms: sync write of the newest
  targets (if any arrived), sync read of registers 56-70 of all six servos,
  IMU read, then one STATE frame pushed to the laptop. The laptop never waits
  on a round trip: it sends targets and reads the newest state. One-off
  packets (torque, gains, ...) are passed through between ticks.
- USB link 1 Mbaud, framed `A5 5A type len payload sum` (layout at the top
  of `bridge.cpp`).
- Measured: 200.0 Hz, no lost frames; a tick's work takes ~2.2 ms of the 5:
  six-servo sync read 1.66 ms (on the wire the replies end 1.43 ms after the
  request, measured on the RX pin with the `bustime` env), IMU ~0.5 ms. So
  ~400 Hz would fit. The sync read is one blocking `Serial2.readBytes()`:
  polling `available()` in a tight loop starves the UART interrupt in this
  Arduino core and cost ~2.4 ms per tick.
- Watchdog: after the laptop has connected, 1 s without any frame (the laptop
  pings every 0.2 s) switches all servos limp.
- `scripts/esp_bridge.py`: `EspPort`, a drop-in for the pyserial port, with
  `port.states` / `port.imu` (streamed). `servo_angles.open_port()` finds the
  ESP automatically and `read_state()` / `read_angles()` use the stream, so
  `servo_web.py` and the other bench scripts work through it; `servo_web.py`
  shows a live IMU plot and logs the IMU too.
- `uv run python scripts/esp_bridge.py`: quick check (rate, tick time, IMU,
  servo 1 ping).
