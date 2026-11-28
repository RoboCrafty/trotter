"""Read Trotter's six joint angles from the STS3215 servos (servo driver on USB).

    python scripts/servo_angles.py          # print joint angles (deg), 10x per second
    python scripts/servo_angles.py zero     # store the current pose as the servos' center
    python scripts/servo_angles.py full_torque   # allow 100% torque (came set to 50%)
    python scripts/servo_angles.py half_torque   # back to the original 50% settings
    python scripts/servo_angles.py gain 32       # position gain P (came set to 16), D = 0

Calibration: put the robot in the reference pose (the one whose joint angles
you measured in Onshape, `ref` below) and run `zero` once. Each servo then
stores that position as its center (count 2048), permanently, and from then
on: joint angle = sign * (count - 2048) * 360/4096 + ref.

`sign` is -1 where the servo counts the opposite way to the simulation's
joint (move the joint the way the simulation calls positive: the printed
angle must go up).

Needs pyserial (uv pip install pyserial). Talks the Feetech protocol
directly: packet = FF FF id length instruction params... checksum.
"""

import glob
import math
import sys
import time

import serial

# Joint (simulation name, without "joint_") -> servo ID, angle in the
# reference pose [deg] (measured in Onshape), direction, and torque per amp
# [N*m/A] from the datasheet: 0.706 for the C044 (1:191), 0.428 for the
# C046 (1:147). In simulation order.
KT_C044, KT_C046 = 0.706, 0.428
JOINTS = {
    "thigh_left":  {"id": 1, "ref": -17.3, "sign": +1, "kt": KT_C044},
    "hip_left":    {"id": 2, "ref": 0.0,   "sign": -1, "kt": KT_C044},
    "knee_left":   {"id": 3, "ref": -31.5, "sign": -1, "kt": KT_C044},
    "thigh_right": {"id": 5, "ref": -17.3, "sign": -1, "kt": KT_C046},
    "hip_right":   {"id": 4, "ref": 0.0,   "sign": -1, "kt": KT_C044},
    "knee_right":  {"id": 6, "ref": -31.5, "sign": +1, "kt": KT_C046},
}

TORQUE_ENABLE, LOCK, PRESENT_POSITION = 40, 55, 56  # register addresses
MAX_TORQUE, OVERLOAD_TORQUE, TORQUE_LIMIT = 16, 36, 48
P_GAIN, D_GAIN = 21, 22


def send(port, servo_id, instruction, params):
    body = [servo_id, len(params) + 2, instruction, *params]
    port.write(bytes([0xFF, 0xFF, *body, ~sum(body) & 0xFF]))


def read_reply(port, with_id=False):
    """Reply packet: FF FF id length error params... checksum. Returns params
    (and the replying servo's ID with `with_id`)."""
    head = port.read(4)
    if len(head) < 4 or head[:2] != b"\xff\xff":
        return (None, None) if with_id else None
    rest = port.read(head[3])
    # Checksum over id, length, error and params: drops replies garbled on the bus.
    ok = len(rest) == head[3] and (~(head[2] + head[3] + sum(rest[:-1])) & 0xFF) == rest[-1]
    params = rest[1:-1] if ok else None
    return (head[2], params) if with_id else params


def write_reg(port, servo_id, address, value):
    send(port, servo_id, 0x03, [address, value])
    read_reply(port)


def read_position(port, servo_id):
    port.reset_input_buffer()
    send(port, servo_id, 0x02, [PRESENT_POSITION, 2])
    data = read_reply(port)
    return None if data is None or len(data) != 2 else data[0] | data[1] << 8


def open_port():
    # macOS (driver on USB) first, then the Pi: driver on USB, or on the GPIO
    # UART (pins 8/10, /dev/serial0).
    ports = (glob.glob("/dev/cu.usbmodem*") + glob.glob("/dev/cu.usbserial*")
             + glob.glob("/dev/cu.wchusbserial*") + glob.glob("/dev/ttyACM*") + glob.glob("/dev/ttyUSB*")
             + glob.glob("/dev/serial0"))
    if not ports:
        sys.exit("No servo driver found. Is its USB cable plugged in?")
    # The ESP32 bridge (firmware/esp32_bridge) answers a ping; a plain servo
    # driver doesn't (and ignores the ping frame).
    if "usbserial" in ports[0] or "ttyUSB" in ports[0]:
        from esp_bridge import try_open
        esp = try_open(ports[0])
        if esp:
            print("Port:", ports[0], "(ESP32 bridge,", esp.hello + ")")
            return esp
    print("Port:", ports[0])
    return serial.Serial(ports[0], 1_000_000, timeout=0.02)


def torque_off(port):
    """Make all joints limp, so they can be moved by hand."""
    for joint in JOINTS.values():
        write_reg(port, joint["id"], TORQUE_ENABLE, 0)


def read_angles(port):
    """Joint name -> angle [deg], or None for a servo that didn't reply.

    One "sync read" request for all six servos; they then reply one after
    the other, in ID order (faster than asking each servo separately)."""
    if hasattr(port, "states"):  # ESP32 bridge: streamed
        return {name: s and s["angle"] for name, s in read_state(port).items()}
    ids = sorted(joint["id"] for joint in JOINTS.values())
    port.reset_input_buffer()
    send(port, 0xFE, 0x82, [PRESENT_POSITION, 2, *ids])  # 0xFE = broadcast ID
    counts = {}
    for _ in ids:
        servo_id, data = read_reply(port, with_id=True)
        if servo_id is None:
            break  # a servo didn't answer: the rest of the replies are lost too
        if data is not None and len(data) == 2:
            counts[servo_id] = data[0] | data[1] << 8
    angles = {}
    for name, joint in JOINTS.items():
        count = counts.get(joint["id"])
        angles[name] = None if count is None else (
            joint["sign"] * (count - 2048) * 360 / 4096 + joint["ref"])
    return angles


def _signed(raw, sign_bit):
    """Feetech stores signs as a flag bit, not two's complement."""
    return -(raw & ((1 << sign_bit) - 1)) if raw & (1 << sign_bit) else raw


def read_state(port):
    """Joint name -> everything the servo measures, or None if it didn't reply:
    angle [deg], speed [rad/s], load [% of max], volts [V], temp [C],
    current [A] and the torque that current makes [N*m] (current x kt).
    One sync read of registers 56-70 for all servos."""
    if hasattr(port, "states"):  # ESP32 bridge: it streams this at 200 Hz already
        return decode_state(port.states[-1]["servos"] if port.states else {})
    ids = sorted(joint["id"] for joint in JOINTS.values())
    port.reset_input_buffer()
    send(port, 0xFE, 0x82, [PRESENT_POSITION, 15, *ids])
    raw = {}
    for _ in ids:
        servo_id, data = read_reply(port, with_id=True)
        if servo_id is None:
            break
        if data is not None and len(data) == 15:
            raw[servo_id] = data
    return decode_state(raw)


def decode_state(raw):
    """Servo id -> 15 raw bytes of registers 56-70, to joint name -> state."""
    state = {}
    for name, joint in JOINTS.items():
        d = raw.get(joint["id"])
        if d is None:
            state[name] = None
            continue
        word = lambda i: d[i] | d[i + 1] << 8  # little-endian, offset from register 56
        sign = joint["sign"]
        load = sign * _signed(word(4), 10) / 10  # its sign = direction of the torque
        current = abs(_signed(word(13), 15)) * 0.0065  # register 69, 6.5 mA per step
        state[name] = {
            "angle": sign * (word(0) - 2048) * 360 / 4096 + joint["ref"],
            "speed": sign * _signed(word(2), 15) * 2 * math.pi / 4096,
            "load": load,
            "volts": d[6] / 10,
            "temp": d[7],
            "current": current,
            "torque": math.copysign(current * joint["kt"], load),
        }
    return state


def main():
    port = open_port()

    if sys.argv[1:] == ["zero"]:
        for name, joint in JOINTS.items():
            write_reg(port, joint["id"], LOCK, 0)             # unlock EEPROM
            write_reg(port, joint["id"], TORQUE_ENABLE, 128)  # current position := 2048
            time.sleep(0.05)
            write_reg(port, joint["id"], LOCK, 1)             # lock EEPROM again
            print(f"{name:12s} now reads {read_position(port, joint['id'])} (should be ~2048)")
        return

    if sys.argv[1:] in (["full_torque"], ["half_torque"]):
        # The servos came set to 50% max torque, with overload protection
        # (blinking LED, torque drops to 20%) above 25% load for 2 s. The
        # simulation assumes full torque: allow 100%, protect above 80%.
        # half_torque puts the original settings back.
        max_torque, overload = (1000, 80) if sys.argv[1] == "full_torque" else (500, 25)
        for name, joint in JOINTS.items():
            write_reg(port, joint["id"], LOCK, 0)  # unlock EEPROM
            for address in (MAX_TORQUE, TORQUE_LIMIT):  # 1000 = 100%, 2 bytes
                send(port, joint["id"], 0x03, [address, max_torque & 0xFF, max_torque >> 8])
                read_reply(port)
            write_reg(port, joint["id"], OVERLOAD_TORQUE, overload)
            write_reg(port, joint["id"], LOCK, 1)  # lock EEPROM again
            print(f"{name:12s} max torque {max_torque // 10}%, overload protection at {overload}%")
        return

    if sys.argv[1:2] == ["gain"] and len(sys.argv) == 3:
        # Position gain P of the servos' own controller: higher = stiffer.
        # They came set to 16 (LeRobot's value); BAM's STS3215 model was
        # identified at the factory default 32, with D = 0.
        p_gain = int(sys.argv[2])
        for name, joint in JOINTS.items():
            write_reg(port, joint["id"], LOCK, 0)  # unlock EEPROM
            write_reg(port, joint["id"], P_GAIN, p_gain)
            write_reg(port, joint["id"], D_GAIN, 0)
            write_reg(port, joint["id"], LOCK, 1)  # lock EEPROM again
            print(f"{name:12s} P = {p_gain}, D = 0")
        return

    torque_off(port)
    print("  ".join(f"{name:>11s}" for name in JOINTS))
    while True:
        angles = read_angles(port).values()
        cells = [f"{'no reply':>11s}" if a is None else f"{a:+7.1f} deg" for a in angles]
        print("  ".join(cells), end="\r", flush=True)
        time.sleep(0.1)


if __name__ == "__main__":
    main()
