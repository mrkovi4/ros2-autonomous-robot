#!/usr/bin/env python3
"""
Gripper node: claw and tilt servos, motorized lift with limit switches.

Claw servo on pin 15, camera tilt servo on pin 16, lift on Titan M2 with an encoder and
top/bottom limit switches on pins 10/11.

Commands on /gripper/cmd (std_msgs/String):
  open | close | grip <deg>       claw
  up | down | lift <0..1> | stop  lift to the top/bottom switch or to a fraction of travel
  calibrate                       bottom -> top, logs the full travel in ticks (enc_travel)
  tilt down | tilt forward | tilt <deg>

State on /gripper/state: "<claw> <lift> h=<height> p=<power> t=<tilt>",
e.g. "closed up h=1.00 p=+0.00 t=down". h=? means the height is not known yet.

Height: the bottom switch is h=0, the top switch is h=1, in between from the encoder. The full
travel is re-measured on every bottom-to-top run, the encoder sign is detected on the first move.
Protections: latches after a switch is passed, debounced switches, switches that fire where the
encoder says they cannot be are ignored, stop on encoder stall, slower near the ends.

All values live in config/base_diff.yaml (gripper); ~/mission.yaml overrides them. The defaults
here match that file so a plain `ros2 run` behaves the same.

  ros2 topic pub --once /gripper/cmd std_msgs/msg/String "{data: lift 0.5}"
  ros2 param set /gripper close_angle -85.0   # applied on the next open/close
"""
import math

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from std_msgs.msg import Bool, Float64, String


class Gripper(Node):
    def __init__(self):
        super().__init__('gripper')
        # Studica driver topics
        self.declare_parameter('grip_topic', '/grip_servo/cmd')  # deg
        self.declare_parameter('tilt_topic', '/tilt_servo/cmd')
        self.declare_parameter('tilt_down_angle', 0.0)  # deg, camera looks down at the jaws
        self.declare_parameter('tilt_forward_angle', 80.0)  # deg, claw up, camera looks forward
        self.declare_parameter('top_topic', '/lift_top/state')
        self.declare_parameter('bottom_topic', '/lift_bottom/state')
        # both switches read true when pressed
        self.declare_parameter('top_invert', False)
        self.declare_parameter('bottom_invert', False)
        # claw; launch files take the angles from base_diff.yaml
        self.declare_parameter('open_angle', -200.0)  # deg
        self.declare_parameter('close_angle', -90.0)  # deg, larger = tighter grip
        # lift
        self.declare_parameter('lift_motor_topic', '/titan0/m_2/cmd')
        self.declare_parameter('lift_enc_topic', '/titan0/m_2/encoder')
        self.declare_parameter('lift_motor_dir', 1.0)  # -1 if "up" moves down
        self.declare_parameter('lift_power_up', 0.5)  # lifts the gripper weight
        self.declare_parameter('lift_power_down', 0.4)  # gravity helps
        self.declare_parameter(
            'lift_power_min', 0.3
        )  # near the ends and for fine positioning
        self.declare_parameter('lift_kp', 3.0)  # power = kp * height error for "lift X"
        self.declare_parameter('lift_hold', 0.0)  # holding power if the lift sags
        self.declare_parameter(
            'enc_travel', 3492.0
        )  # ticks bottom to top, 0 = measure on the switches
        self.declare_parameter(
            'enc_sign', 0.0
        )  # +1 if ticks grow upwards, 0 = detect
        self.declare_parameter('enc_travel_min', 1000.0)  # shorter travel = false switch, ignore
        self.declare_parameter(
            'limit_ticks', 3
        )  # ticks a switch must be pressed to count
        # s of motor power without encoder change -> stop
        self.declare_parameter('stall_time', 0.8)
        self.declare_parameter('max_move_time', 10.0)  # s per move
        self.declare_parameter('lift_tol', 0.03)  # fraction of travel
        self.declare_parameter('rate', 20.0)

        g = self.param
        self.grip_pub = self.create_publisher(Float64, g('grip_topic'), 10)
        self.tilt_pub = self.create_publisher(Float64, g('tilt_topic'), 10)
        self.motor_pub = self.create_publisher(Float64, g('lift_motor_topic'), 10)
        self.create_subscription(
            Float64, g('lift_enc_topic'), self.enc_cb, qos_profile_sensor_data
        )
        self.enc = None
        self.enc_t = None
        self.enc_bottom = None  # ticks at the bottom switch
        self.travel = abs(g('enc_travel')) or None
        self.stall_ref = None  # (t, ticks, power) for stall detection
        self.enc_lo = self.enc_hi = None  # tick range seen, to tell if the encoder works at all
        self.enc_valid = False
        self.enc_sign = (
            float(g('enc_sign')) or None
        )  # None until detected
        self.enc_bad = False
        self._enc_warned = False
        self.top_latch = False  # top was hit, not moved down since
        self.enc_top = None  # ticks where the top switch was hit
        self.enc_bot = None  # ticks where the bottom switch was hit
        self._top_prev = self._bot_prev = False
        self.bot_latch = False
        self._top_n = self._bot_n = 0  # consecutive ticks pressed
        self._both_warned = False
        self._fake_top_warned = self._fake_bot_warned = False
        self._tr_warned = False
        self._was_top = self._was_bot = None  # switch states on the previous tick
        self._wrong_pend = None  # [unexpected switch, ticks pressed]
        self._last_power = 0.0  # lift power on the previous tick (+ = up)
        self.state_pub = self.create_publisher(String, '/gripper/state', 10)
        self.create_subscription(String, '/gripper/cmd', self.cmd_cb, 10)
        self.create_subscription(
            Bool, g('top_topic'), lambda m: self.limit_cb('top', m), qos_profile_sensor_data
        )
        self.create_subscription(
            Bool, g('bottom_topic'), lambda m: self.limit_cb('bottom', m), qos_profile_sensor_data
        )

        self.grip = 'open'
        self.grip_angle = g('open_angle')
        self.tilt, self.tilt_angle = 'down', g('tilt_down_angle')  # look down on start
        self.top = False  # after inversion
        self.bottom = False
        self.h = None  # 0..1, None if unknown
        self.target = None  # 0..1, None = hold
        self.move_t0 = 0.0  # start of the current move
        self.lift_state = 'middle'
        self.calib = None  # calibration phase or None
        self.create_timer(1.0 / g('rate'), self.tick)
        self.get_logger().info(
            'gripper: /gripper/cmd — open/close/grip N/up/down/lift X/stop/calibrate; клешня'
            f' {g("open_angle"):.0f}°/{g("close_angle"):.0f}°, ход {g("enc_travel"):.0f} тиков'
        )

    def param(self, name):
        return self.get_parameter(name).value

    def now(self):
        return self.get_clock().now().nanoseconds / 1e9

    # inputs
    def limit_cb(self, which, msg):
        v = bool(msg.data)
        if self.get_parameter(which + '_invert').value:
            v = not v
        setattr(self, which, v)

    def enc_cb(self, msg):
        self.enc = float(msg.data)
        self.enc_t = self.now()

    def cmd_cb(self, msg):
        words = msg.data.strip().lower().split()
        if not words:
            return
        c = words[0]
        g = self.param
        try:
            if c == 'open':
                self.grip, self.grip_angle = 'open', g('open_angle')
            elif c == 'close':
                self.grip, self.grip_angle = 'closed', g('close_angle')
            elif c == 'grip':
                self.grip, self.grip_angle = 'angle', float(words[1])
            elif c == 'tilt':
                w = words[1]
                if w in ('down', 'forward'):
                    self.tilt, self.tilt_angle = w, g(f'tilt_{w}_angle')
                else:
                    self.tilt, self.tilt_angle = f'{float(w):.0f}', float(w)
            elif c == 'up':
                self.set_target(1.0)
            elif c == 'down':
                self.set_target(0.0)
            elif c == 'lift':
                self.set_target(max(0.0, min(1.0, float(words[1]))))
            elif c == 'stop':
                self.target, self.calib = None, None
            elif c == 'calibrate':
                self.target, self.calib = None, 'to_bottom'
                self.move_t0 = self.now()
            else:
                raise ValueError
        except (ValueError, IndexError):
            self.get_logger().warn(f'не понял команду: {msg.data!r}')
            return
        self.get_logger().info(f'команда: {msg.data}')

    def set_target(self, x):
        self.calib = None
        self.target = x
        self.move_t0 = self.now()

    # main loop
    def tick(self):
        t = self.now()
        # servo angles are sent every tick, so a driver restart doesn't matter
        self.grip_pub.publish(Float64(data=float(self.grip_angle)))
        self.tilt_pub.publish(Float64(data=float(self.tilt_angle)))
        self.tick_motor(t)
        hs = '?' if self.h is None else f'{self.h:.2f}'
        ps = f' p={self._last_power:+.2f}'
        self.state_pub.publish(
            String(data=f'{self.grip} {self.lift_state} h={hs}{ps} t={self.tilt}')
        )

    # lift
    def tick_motor(self, t):
        g = self.param
        ed = self.enc_sign  # detected from motion
        enc_ok = self.enc is not None and self.enc_t is not None and t - self.enc_t < 1.0
        if enc_ok:
            self.enc_lo = self.enc if self.enc_lo is None else min(self.enc_lo, self.enc)
            self.enc_hi = self.enc if self.enc_hi is None else max(self.enc_hi, self.enc)
            if not self.enc_valid and self.enc_hi - self.enc_lo > 50:
                self.enc_valid = True
                self.get_logger().info('подъём: энкодер считает — высота по энкодеру')
            if (
                not self.enc_valid
                and abs(self._last_power) > 0
                and t - self.move_t0 > 2.0
                and not self._enc_warned
            ):
                self._enc_warned = True
                self.get_logger().warn(
                    'подъём: энкодер НЕ меняется (провод? разъём 2?) — '
                    'работаю только по концевикам'
                )
        raw_ok = enc_ok  # ticks arrive, enough to detect the sign
        enc_ok = enc_ok and self.enc_valid and ed is not None and not self.enc_bad
        up_ticks = ed * self.enc if enc_ok else None  # ticks with "up = more"

        # Plausibility: with a known height a switch that fires where it can't be is false. A false
        # top switch at h=0.15 used to latch the lift and stop the mission; a real jam is still
        # caught
        # by the stall check.
        top, bot = self.top, self.bottom
        if up_ticks is not None and self.enc_bottom is not None and self.travel:
            h_est = (up_ticks - self.enc_bottom) / self.travel
            if top and h_est < 0.7:
                top = False
                if not self._fake_top_warned:
                    self._fake_top_warned = True
                    self.get_logger().warn(
                        f'подъём: ВЕРХНИЙ концевик нажат на высоте {h_est:.2f} — ложный '
                        '(провод/крепление концевика пин 10?), не верю'
                    )
            elif not top:
                self._fake_top_warned = False
            if bot and h_est > 0.3:
                bot = False
                if not self._fake_bot_warned:
                    self._fake_bot_warned = True
                    self.get_logger().warn(
                        f'подъём: НИЖНИЙ концевик нажат на высоте {h_est:.2f} — ложный '
                        '(провод/крепление концевика пин 11?), не верю'
                    )
            elif not bot:
                self._fake_bot_warned = False

        # Stable switch: pressed for limit_ticks ticks while the other one is not. Motor noise gave
        # short
        # false bottom presses near the top, which reset the encoder zero. Zero, travel, latches
        # and
        # h=0/1 use stable switches only; the immediate "don't push into a switch" uses the raw
        # signal.
        self._top_n = self._top_n + 1 if (top and not bot) else 0
        self._bot_n = self._bot_n + 1 if (bot and not top) else 0
        top_ok = self._top_n >= g('limit_ticks')
        bot_ok = self._bot_n >= g('limit_ticks')
        if top and bot and not self._both_warned:
            self._both_warned = True
            self.get_logger().warn(
                'подъём: нажаты ОБА концевика сразу — помехи/провод (пины 10, 11)? '
                'Не верю ни одному, пока не отпустится'
            )

        # 0) Latches: the carriage can overshoot a switch and release it. After the top switch, no
        # more up until we have moved down, and vice versa.
        if top_ok:
            self.top_latch = True
        if bot_ok:
            self.bot_latch = True
        last = self._last_power
        if last < 0 and not top:
            self.top_latch = False  # moving down and the top switch is released
        if last > 0 and not bot:
            self.bot_latch = False

        # Encoder ticks at the moment a switch was hit: don't go past them even if the switch was
        # overshot and released.
        top_new = top_ok and not self._top_prev  # just became stable
        if up_ticks is not None:
            if top_ok and not self._top_prev:
                self.enc_top = up_ticks
            if bot_ok and not self._bot_prev:
                self.enc_bot = up_ticks
        self._top_prev, self._bot_prev = top_ok, bot_ok

        # 1) switches are exact references: bottom = encoder zero, top = full travel
        if bot_ok and up_ticks is not None:
            self.enc_bottom = up_ticks
        if top_new and up_ticks is not None:  # measure travel once per top hit
            if self.enc_bottom is not None:
                tr = up_ticks - self.enc_bottom
                if tr < g('enc_travel_min'):
                    if not self._tr_warned:
                        self._tr_warned = True
                        self.get_logger().warn(
                            f'подъём: ход {tr:.0f} тиков — меньше enc_travel_min, не верю '
                            '(ложный нижний концевик?)'
                        )
                elif (
                    self.travel is None or abs(tr - self.travel) > 0.03 * self.travel or self.calib
                ):
                    # calibrate always reports a fresh value
                    self.travel = tr
                    self.get_logger().info(
                        f'подъём: полный ход = {tr:.0f} тиков '
                        f'(впиши enc_travel: {tr:.1f} в base_diff.yaml, раздел gripper)'
                    )
            elif self.travel:
                # travel known, so the bottom is known too
                self.enc_bottom = up_ticks - self.travel
        # 2) height from a switch or the encoder, otherwise unknown
        h_enc = False
        if top_ok:
            self.h = 1.0
        elif bot_ok:
            self.h = 0.0
        elif up_ticks is not None and self.enc_bottom is not None and self.travel:
            self.h = max(0.0, min(1.0, (up_ticks - self.enc_bottom) / self.travel))
            h_enc = True
        else:
            self.h = None  # off the switch and travel unknown

        # 3) direction and power (+ = up)
        pu, pd, pmin = g('lift_power_up'), g('lift_power_down'), g('lift_power_min')
        power, homing = 0.0, False
        if self.calib is not None:
            if self.calib == 'to_bottom':
                power = -pd
                if bot_ok:  # stable, not a bounce
                    self.calib = 'to_top'
                    self.move_t0 = t
            elif self.calib == 'to_top':
                power = pu
                if top_ok:  # travel was measured in step 1 of this tick
                    self.calib = None
                    tr = f'{self.travel:.0f}' if self.travel else '? (энкодер не отвечает)'
                    self.get_logger().info(f'КАЛИБРОВКА ГОТОВА: ход {tr} тиков')
                    power = 0.0
        elif self.target is not None:
            if self.target >= 0.999:
                power = 0.0 if (top or self.top_latch) else pu
            elif self.target <= 0.001:
                power = 0.0 if (bot or self.bot_latch) else -pd
            elif up_ticks is None and bot:
                # at the bottom without an encoder: "lift X" is impossible
                self.get_logger().warn(
                    'подъём: lift X без работающего энкодера невозможно — '
                    'только up / down (кнопки)'
                )
                self.target = None
            elif self.enc_bottom is None:
                power, homing = -pd, True  # no height yet, find the bottom first
            elif not self.travel:
                power, homing = pu, True  # bottom known, travel not: go to the top
            else:
                err = self.target - self.h
                if abs(err) <= g('lift_tol'):
                    power = 0.0
                else:
                    power = math.copysign(
                        min(pu if err > 0 else pd, max(pmin, g('lift_kp') * abs(err))), err
                    )
            if power == 0.0:
                self.target = None  # arrived
        # Slower near the ends, only when the height comes from the encoder (a stale height would
        # otherwise cut the power and the lift wouldn't start moving down).
        if h_enc and power != 0.0:
            if (power > 0 and self.h > 0.9) or (power < 0 and self.h < 0.1):
                power = math.copysign(
                    min(abs(power), max(pmin, 0.6 * (pu if power > 0 else pd))), power
                )

        # 4) protections
        # a switch pressed while moving always stops, even the "wrong" one (motor sign inverted)
        hit_top = top and self._was_top is False
        hit_bot = bot and self._was_bot is False
        self._was_top, self._was_bot = top, bot
        last = self._last_power  # direction actually driven last tick
        # wrong switch held for limit_ticks while moving -> stop (2 ticks gave false stops near the
        # top)
        if last != 0.0 and ((last > 0 and hit_bot) or (last < 0 and hit_top)):
            self._wrong_pend = ['bot' if last > 0 else 'top', 0]
        pend = self._wrong_pend
        if pend is not None:
            still = (bot and not top) if pend[0] == 'bot' else (top and not bot)
            if not still:
                self._wrong_pend = None  # released: it was a bounce
            else:
                pend[1] += 1
        if pend is not None and self._wrong_pend is not None and pend[1] >= g('limit_ticks'):
            self._wrong_pend = None
            self.get_logger().warn(
                'подъём: сработал НЕ ТОТ концевик ('
                + (
                    'нижний при движении вверх'
                    if pend[0] == 'bot'
                    else 'верхний при движении вниз'
                )
                + ') -> СТОП. Раз в несколько запусков — концевик/провод болтается; '
                'каждый раз в одну сторону — знак мотора: lift_motor_dir'
            )
            self.target, self.calib, power = None, None, 0.0
        if (power > 0 and (top or self.top_latch)) or (power < 0 and (bot or self.bot_latch)):
            power = 0.0  # don't push into or past a switch
        if up_ticks is not None:  # encoder says we are at the switch already
            if power > 0 and self.enc_top is not None and up_ticks >= self.enc_top - 3:
                power = 0.0
            if power < 0 and self.enc_bot is not None and up_ticks <= self.enc_bot + 3:
                power = 0.0
        moving = power != 0.0
        if (
            moving
            and t - self.move_t0 > g('max_move_time')
            and (self.target is not None or self.calib)
        ):
            self.get_logger().warn(
                'подъём: слишком долго — стоп (концевик? мотор? питание Titan?)'
            )
            self.target, self.calib, power = None, None, 0.0
        if moving and raw_ok and not self.enc_bad:
            if self.stall_ref is not None and (self.stall_ref[2] > 0) != (power > 0):
                self.stall_ref = None  # direction changed, start over
            if self.stall_ref is None:
                self.stall_ref = (t, self.enc, power)
            elif t - self.stall_ref[0] > g('stall_time'):
                d = self.enc - self.stall_ref[1]  # raw ticks over the window
                if abs(d) < 2 and self.enc_valid and self.enc_sign is not None:
                    self.get_logger().warn(
                        'подъём: мотор крутит, а энкодер стоит -> СТОП (упор? провод энкодера?)'
                    )
                    self.target, self.calib, power = None, None, 0.0
                elif abs(d) > 20:
                    sgn = (
                        1.0 if d * self.stall_ref[2] > 0 else -1.0
                    )  # ticks grow while moving up?
                    if self.enc_sign is None:
                        self.enc_sign = sgn
                        self.get_logger().info(
                            f'подъём: знак энкодера определён сам: {sgn:+.0f} (тики '
                            + ('растут' if sgn > 0 else 'уменьшаются')
                            + ' при подъёме)'
                        )
                    elif sgn != self.enc_sign:
                        self.enc_bad = True  # inconsistent sign, stop trusting the encoder
                        self.get_logger().warn(
                            'подъём: энкодер считает то туда, то сюда — '
                            'отключаю его, работаю по концевикам (провод энкодера?)'
                        )
                self.stall_ref = (t, self.enc, power)
        else:
            self.stall_ref = None
        if power == 0.0 and not bot and self.calib is None:
            power = g('lift_hold')  # holding power, usually 0

        if self.calib is not None:
            self.lift_state = 'calibrating'
        elif homing:
            self.lift_state = 'homing'
        elif power > g('lift_hold') + 1e-6:
            self.lift_state = 'moving_up'
        elif power < 0:
            self.lift_state = 'moving_down'
        else:
            self.lift_state = self.state_at(self.h)
        self._last_power = power if abs(power) > g('lift_hold') + 1e-6 else 0.0
        self.motor_pub.publish(
            Float64(data=float(max(-1.0, min(1.0, g('lift_motor_dir') * power))))
        )

    @staticmethod
    def state_at(h):
        if h is None:
            return 'middle'
        if h >= 0.99:
            return 'up'
        if h <= 0.01:
            return 'down'
        return 'middle'


def main():
    rclpy.init()
    node = Gripper()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            node.motor_pub.publish(Float64(data=0.0))
        except Exception:
            pass
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
