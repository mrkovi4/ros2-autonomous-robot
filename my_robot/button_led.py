#!/usr/bin/env python3
"""
Start button and status LEDs on the VMX (used by cover_all, teach and mission).

Wiring: start button on DIO 8 (FlexDIO input), green LED on DIO 12, red LED on DIO 13.
Topics come from the Studica driver: /start_button/state, /green_led/cmd, /red_led/cmd.
"""
from std_msgs.msg import Bool


class Button:
    def __init__(self, name):
        self.name = name
        self.value = False  # pressed now (after inversion)
        self.prev = False  # state on the previous tick
        self.last_press = 0.0
        self.last_msg = None  # time of the last driver message, None until the first one

    def update(self, value, now):
        if self.last_msg is None:
            # Treat the first message as the initial state, otherwise it would look like a press.
            self.prev = value
        self.value = value
        self.last_msg = now

    def pressed(self, now, debounce):
        # A press is a rising edge: the driver keeps sending True while the button is held.
        result = False
        if self.value and not self.prev:
            # debounce
            if now - self.last_press > debounce:
                self.last_press = now
                result = True
        self.prev = self.value
        return result

    def alive(self, now):
        return self.last_msg is not None and now - self.last_msg < 2.0


class Led:
    def __init__(self, publisher):
        self.pub = publisher
        self.on = None  # last value sent, None before the first publish
        self.blink_count = 0
        self.refresh_count = 0

    def set(self, on):
        # Publish on change; re-send every 20 ticks in case the driver started after us.
        self.refresh_count += 1
        if on != self.on or self.refresh_count >= 20:
            msg = Bool()
            msg.data = bool(on)
            self.pub.publish(msg)
            self.on = on
            self.refresh_count = 0

    def blink(self, period_ticks):
        # Toggle every period_ticks ticks (timer is 20 Hz: 10 = slow, 2 = fast blink).
        self.blink_count += 1
        if self.blink_count >= period_ticks:
            self.blink_count = 0
            self.set(not self.on)
        else:
            self.set(self.on)  # just the periodic refresh
