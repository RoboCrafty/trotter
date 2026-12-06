"""PS4 controller over Bluetooth -> the same command the phone remote sends.

    Right stick  up/down    walk forward / backward
    Right stick  left/right turn in place
    Left stick   left/right sidestep
    X                       play / pause (same as Start/Resume on the page, or Enter)
    Options                 start / resume          Circle  stop (always: panic button)

Feedback: the lightbar shows the state (green = running, blue = ready, red =
paused / fell / stopped) and the controller buzzes when it starts, and twice
when the robot falls or is stopped. Both are best effort: if they aren't
allowed, the controller still drives the robot.
"""
import glob
import math
import os
import select
import threading
import time

import numpy as np
from evdev import InputDevice, ecodes, ff, list_devices

DEADZONE = 0.10   # ignore stick movement smaller than this (drift)
RATE = 0.02       # send a command every 20 ms (50 Hz), even when sticks are still
AXES = (ecodes.ABS_X, ecodes.ABS_Y, ecodes.ABS_RX, ecodes.ABS_RY)
INVERTED = {ecodes.ABS_Y, ecodes.ABS_RY}  # stick up reads as a low number, so flip it

GREEN, BLUE, RED = (0, 255, 0), (0, 0, 255), (255, 0, 0)
LED_HINT = ("Lightbar not writable (the Pi only lets root change it). One-time fix on the Pi, "
            "in /etc/udev/rules.d/99-ds4-led.rules:\n"
            '  ACTION=="add", SUBSYSTEM=="leds", RUN+="/bin/chgrp input /sys%p/brightness", '
            'RUN+="/bin/chmod g+w /sys%p/brightness"\n'
            "then reconnect the controller.")


def start_gamepad(web, max_cmd):
    """Start the controller thread. max_cmd = (vx, vy, yaw) at full stick."""
    threading.Thread(target=_run, args=(web, np.array(max_cmd)), daemon=True).start()


def _find():
    """The DualShock 4 shows up as three devices that all contain "Wireless
    Controller" in their name (sticks and buttons, "Motion Sensors", "Touchpad").
    Pick the one that has the right stick and the Options button."""
    for path in list_devices():
        dev = InputDevice(path)
        caps = dev.capabilities()
        axes = [c[0] if isinstance(c, tuple) else c for c in caps.get(ecodes.EV_ABS, [])]
        if ("Wireless Controller" in dev.name and ecodes.ABS_RX in axes
                and ecodes.BTN_START in caps.get(ecodes.EV_KEY, [])):
            return dev
    return None


def _shape(v):
    """Apply the deadzone and rescale, so full stick still gives 1.0."""
    if abs(v) < DEADZONE:
        return 0.0
    return math.copysign((abs(v) - DEADZONE) / (1 - DEADZONE), v)


class Feedback:
    """Lightbar colour and rumble. Every failure is swallowed: this must never
    get in the way of driving the robot."""

    def __init__(self, dev):
        self.dev, self.effect, self.leds, self.warned = dev, None, None, False
        for red in glob.glob("/sys/class/leds/*:red"):
            if "054C" in os.path.realpath(red).upper():  # a Sony (DualShock) lightbar
                self.leds = [red[:-3] + c for c in ("red", "green", "blue")]
                break
        try:  # one short rumble effect, replayed on demand
            rumble = ff.Rumble(strong_magnitude=0xC000, weak_magnitude=0x6000)
            self.effect = dev.upload_effect(ff.Effect(
                ecodes.FF_RUMBLE, -1, 0, ff.Trigger(0, 0), ff.Replay(200, 0),
                ff.EffectType(ff_rumble_effect=rumble)))
        except (OSError, AttributeError):
            self.effect = None

    def color(self, rgb):
        if not self.leds:
            return
        try:
            for path, value in zip(self.leds, rgb):
                with open(path + "/brightness", "w") as f:
                    f.write(str(value))
        except OSError:
            self.leds = None
            if not self.warned:
                self.warned = True
                print(LED_HINT)

    def buzz(self, pulses=1):
        if self.effect is None:
            return

        def play():
            try:
                for _ in range(pulses):
                    self.dev.write(ecodes.EV_FF, self.effect, 1)
                    time.sleep(0.35)
            except OSError:
                pass
        threading.Thread(target=play, daemon=True).start()

    def state_changed(self, old, new):
        running = new.startswith("running")
        if running:
            self.color(GREEN)
            self.buzz(1)
        elif new.startswith(("paused", "stopped")):
            self.color(RED)
            if old.startswith("running"):  # it was walking and now it isn't: fell or stopped
                self.buzz(2)
        else:  # starting, ready, "hold it upright first"
            self.color(BLUE)


def _run(web, max_cmd):
    dev, ranges, axes, fb, last_state = None, {}, {}, None, ""
    while True:
        if dev is None:
            dev = _find()
            if dev is None:
                time.sleep(2)  # not connected yet: keep looking
                continue
            ranges = {c: (dev.absinfo(c).min, dev.absinfo(c).max) for c in AXES}
            axes = {c: 0.0 for c in AXES}
            fb, last_state = Feedback(dev), ""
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
                        if ev.code == ecodes.BTN_SOUTH:    # X: play / pause
                            (web.stop if web.state.startswith("running") else web.start).set()
                        elif ev.code == ecodes.BTN_START:  # Options
                            web.start.set()
                        elif ev.code == ecodes.BTN_EAST:   # Circle: always stops
                            web.stop.set()
        except OSError:
            print("Gamepad disconnected: robot stands until it's back")
            dev = None
            web.command, web.t_cmd = np.zeros(3), time.monotonic()
            continue

        if web.state != last_state:  # show the state on the lightbar
            fb.state_changed(last_state, web.state)
            last_state = web.state

        # Right stick: walk (up/down) and turn in place (left/right).
        # Left stick: sidestep (left/right); its up/down does nothing.
        vx = _shape(axes[ecodes.ABS_RY]) * max_cmd[0]   # stick up = forward
        vy = -_shape(axes[ecodes.ABS_X]) * max_cmd[1]   # stick right = step right
        wz = -_shape(axes[ecodes.ABS_RX]) * max_cmd[2]  # stick right = turn right
        web.command = np.array([vx, vy, wz])
        web.t_cmd = time.monotonic()
