"""Measure a servo's top speed with step moves, to tell its gear ratio.

    python scripts/servo_speed_test.py knee_left 60     # joint, step size [deg]

The joint jumps back and forth by the step (no speed or acceleration limit)
while its position is sampled as fast as the bus allows; the fastest part
of each move is the servo's top speed. Hang the robot so the leg swings
freely. STS3215 at 7.4 V, no load: 1:345 ~4.7 rad/s, 1:191 ~8.5, 1:147 ~11
(a light leg costs a little, low supply voltage costs a lot: watch "volts").
"""

import math
import sys
import time

from servo_angles import JOINTS, TORQUE_ENABLE, open_port, read_reply, send, torque_off, write_reg

GOAL_POSITION, ACCEL_REG, PRESENT_POSITION, PRESENT_VOLTAGE = 42, 41, 56, 62


def read(port, servo_id, address, size):
    port.reset_input_buffer()
    send(port, servo_id, 0x02, [address, size])
    data = read_reply(port)
    if data is None or len(data) != size:
        return None
    return data[0] if size == 1 else data[0] | data[1] << 8


def main():
    name, step_deg = sys.argv[1], float(sys.argv[2])
    servo_id = JOINTS[name]["id"]
    port = open_port()
    start = read(port, servo_id, PRESENT_POSITION, 2)
    step = round(step_deg * 4096 / 360)
    write_reg(port, servo_id, ACCEL_REG, 0)  # no acceleration limit
    goal = start
    send(port, servo_id, 0x03, [GOAL_POSITION, goal & 0xFF, goal >> 8, 0, 0, 0, 0])
    read_reply(port)
    write_reg(port, servo_id, TORQUE_ENABLE, 1)
    time.sleep(0.5)

    speeds, volts = [], []
    for move in range(6):
        goal = start + (step if move % 2 == 0 else 0)
        send(port, servo_id, 0x03, [GOAL_POSITION, goal & 0xFF, goal >> 8, 0, 0, 0, 0])  # speed 0 = max
        read_reply(port)
        samples = []
        t_end = time.monotonic() + 0.6
        while time.monotonic() < t_end:
            count = read(port, servo_id, PRESENT_POSITION, 2)
            if count is not None:
                samples.append((time.monotonic(), count))
        v = read(port, servo_id, PRESENT_VOLTAGE, 1)
        volts.append(v / 10 if v else float("nan"))
        # Fastest speed over ~10 ms windows (single samples are too noisy).
        best = 0.0
        for i in range(len(samples)):
            for j in range(i + 1, len(samples)):
                if samples[j][0] - samples[i][0] >= 0.01:
                    dq = abs(samples[j][1] - samples[i][1]) * 2 * math.pi / 4096
                    best = max(best, dq / (samples[j][0] - samples[i][0]))
                    break
        speeds.append(best)
        if move == 0:  # show the first move: angle [deg from start] every 10 ms
            trace, next_t = [], samples[0][0] if samples else 0
            for t, c in samples:
                if t >= next_t:
                    trace.append(f"{(c - start) * 360 / 4096:+.0f}")
                    next_t += 0.01
            print("  first move, every 10 ms:", " ".join(trace[:40]))
        rate = len(samples) / 0.6
        print(f"move {move + 1}: top speed {best:5.2f} rad/s   ({rate:.0f} samples/s, {volts[-1]:.1f} V)")

    torque_off(port)
    top = sorted(speeds)[len(speeds) // 2]
    print(f"\nMedian top speed: {top:.1f} rad/s")
    for ratio, nominal in (("1:345", 4.7), ("1:191", 8.5), ("1:147", 11.0)):
        print(f"  {ratio}: ~{nominal} rad/s{'   <- closest' if abs(top - nominal) == min(abs(top - n) for n in (4.7, 8.5, 11.0)) else ''}")


if __name__ == "__main__":
    main()
