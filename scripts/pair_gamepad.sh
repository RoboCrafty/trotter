#!/bin/bash
# Pair the PS4 controller with THIS machine (the Pi), without looking up its address.
#
#   1. Put the controller in pairing mode: hold Share + PS until the light bar
#      flashes quickly (about 3 times a second).
#   2. bash scripts/pair_gamepad.sh
#
# A controller remembers one Bluetooth host: pairing it with the Mac makes it
# forget the Pi, so the Pi has to pair again. To avoid this when testing on the
# Mac, use a USB cable there instead (no pairing); the Pi's Bluetooth pairing
# stays as it is.
set -u
bluetoothctl power on >/dev/null
# Forget any old entry (its keys are stale after pairing with another host).
for mac in $(bluetoothctl devices | awk '/Wireless Controller/ {print $2}'); do
    bluetoothctl remove "$mac" >/dev/null
done
echo "Scanning for 15 s (controller in pairing mode?)..."
bluetoothctl --timeout 15 scan on >/dev/null
mac=$(bluetoothctl devices | awk '/Wireless Controller/ {print $2; exit}')
if [ -z "$mac" ]; then
    echo "No controller found. Hold Share + PS until the light bar flashes quickly, then run again."
    exit 1
fi
echo "Found $mac"
bluetoothctl pair "$mac" && bluetoothctl trust "$mac" && bluetoothctl connect "$mac"
