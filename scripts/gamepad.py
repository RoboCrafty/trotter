"""PS4 controller over Bluetooth -> the same command the phone remote sends."""
import math
import select
import threading
import time

import numpy as np
from evdev import InputDevice, ecodes, list_devices

DEADZONE = 0.10   # ignore stick movement smaller than this (drift)
RATE = 0.02       # send a command every 20 ms (50 Hz), even when sticks are still
AXES = (ecodes.ABS_X, ecodes.ABS_Y, ecodes.ABS_RX, ecodes.ABS_RY)
INVERTED = {ecodes.ABS_Y, ecodes.ABS_RY}  # stick up reads as a low number, so flip it


def start_gamepad(web, max_cmd):
    """Start the controller thread. max_cmd = (vx, vy, yaw) at full stick."""
    threading.Thread(target=_run, args=(web, np.array(max_cmd)), daemon=True).start()


def _find():
    for path in list_devices():
        dev = InputDevice(path)
        if "Wireless Controller" in dev.name:  # the DualShock 4's Bluetooth name
            return dev
    return None


def _shape(v):
    """Apply the deadzone and rescale, so full stick still gives 1.0."""
    if abs(v) < DEADZONE:
        return 0.0
    return math.copysign((abs(v) - DEADZONE) / (1 - DEADZONE), v)


def _run(web, max_cmd):
    dev, ranges, axes = None, {}, {}
    while True:
        if dev is None:
            dev = _find()
            if dev is None:
                time.sleep(2)  # not connected yet: keep looking
                continue
            ranges = {c: (dev.absinfo(c).min, dev.absinfo(c).max) for c in AXES}
            axes = {c: 0.0 for c in AXES}
            print("Gamepad connected:", dev.name)

        try:
            ready, _, _ = select.select([dev.fd], [], [], RATE)
            if ready:
                for ev in dev.read():
                    if ev.type == ecodes.EV_ABS and ev.code in ranges:
                        lo, hi = ranges[ev.code]
                        v = 2 * (ev.value - lo) / (hi - lo) - 1  # -1..1
                        axes[ev.code] = -v if ev.code in INVERTED else v
                    elif ev.type == ecodes.EV_KEY and ev.value == 1:  # button pressed
                        if ev.code == ecodes.BTN_START:    # Options
                            web.start.set()
                        elif ev.code == ecodes.BTN_EAST:   # Circle
                            web.stop.set()
        except OSError:
            print("Gamepad disconnected: robot stands until it's back")
            dev = None
            web.command, web.t_cmd = np.zeros(3), time.monotonic()
            continue

        # Left stick: walk and sidestep. Right stick: turn in place.
        vx = _shape(axes[ecodes.ABS_Y]) * max_cmd[0]    # stick up = forward
        vy = -_shape(axes[ecodes.ABS_X]) * max_cmd[1]   # stick right = step right
        wz = -_shape(axes[ecodes.ABS_RX]) * max_cmd[2]  # stick right = turn right
        web.command = np.array([vx, vy, wz])
        web.t_cmd = time.monotonic()