"""Drive the robot with the arrow keys by publishing geometry_msgs/Twist on /cmd_vel.

Keys (the terminal window must be focused):
    Up / Down     forward / backward  (speed changes by 0.1 m/s per press)
    Left / Right  turn left / right   (turn rate changes by 0.25 rad/s per press)
    Space         stop
    q             quit

Why "per press" and not "while held": a terminal only reports key presses, never
key releases, so a robot that stops the instant you let go isn't possible here.
Each press nudges the target speed instead, and the robot keeps going until you
press Space.
"""
import os
import select
import sys
import termios
import tty

import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node

# Limits match the DiffDrive plugin limits in the world file (0.5 m/s, 1 rad/s)
MAX_LINEAR = 0.5
MAX_ANGULAR = 1.0
LINEAR_STEP = 0.1
ANGULAR_STEP = 0.25

# Arrow keys arrive as 3-byte escape sequences: ESC [ A/B/C/D
UP, DOWN, RIGHT, LEFT = '\x1b[A', '\x1b[B', '\x1b[C', '\x1b[D'


def clamp(value, limit):
    return max(-limit, min(limit, value))


def apply_key(key, linear, angular):
    """Return the new (linear, angular) after one key press."""
    if key == UP:
        linear += LINEAR_STEP
    elif key == DOWN:
        linear -= LINEAR_STEP
    elif key == LEFT:
        angular += ANGULAR_STEP      # +z is counter-clockwise = left turn
    elif key == RIGHT:
        angular -= ANGULAR_STEP
    elif key == ' ':
        linear, angular = 0.0, 0.0
    # round() avoids float drift like 0.30000000000000004
    return (round(clamp(linear, MAX_LINEAR), 3),
            round(clamp(angular, MAX_ANGULAR), 3))


def read_key(timeout):
    """Wait up to `timeout` s for a key; return it ('' if none)."""
    if not select.select([sys.stdin], [], [], timeout)[0]:
        return ''
    # os.read, not sys.stdin.read: Python's buffered stdin would swallow the rest
    # of an arrow key's "ESC [ A" bytes, and select() would then never see them.
    data = os.read(sys.stdin.fileno(), 8).decode(errors='ignore')
    # An arrow key arrives as 3 bytes; anything else is a single character
    return data[:3] if data.startswith('\x1b[') else data[:1]


def main():
    rclpy.init()
    node = Node('teleop_arrows')
    pub = node.create_publisher(Twist, '/cmd_vel', 10)

    print(__doc__)
    settings = termios.tcgetattr(sys.stdin)
    tty.setcbreak(sys.stdin.fileno())  # read keys instantly, no Enter needed
    linear = angular = 0.0
    try:
        while rclpy.ok():
            key = read_key(0.1)
            if key == 'q':
                break
            linear, angular = apply_key(key, linear, angular)

            msg = Twist()
            msg.linear.x = linear
            msg.angular.z = angular
            pub.publish(msg)  # published every 0.1 s, even with no key press
            if key:
                print(f'\rlinear={linear:+.2f} m/s  angular={angular:+.2f} rad/s   ',
                      end='', flush=True)
    finally:
        pub.publish(Twist())  # always send a stop on exit
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, settings)
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
