"""Drive to a goal using the VLA planning server (vla/serve.sh) in a live loop.

Each cycle the robot stops, sends the current camera image, depth image and
true pose to the planning server, gets back waypoints (from VAMOS, checked
against the depth image), and drives them with a pure-pursuit controller. Then
it replans, until it is within `arrive_radius` of the goal.

States:
  SETTLE    stop and wait a moment, so the images match the robot's pose
  PLANNING  waiting for the server (VAMOS takes a few seconds; robot stays still)
  FOLLOW    drive along the waypoints (pure pursuit), then replan
  TURN      rotate in place (goal is off-screen, or nothing in view is drivable)
  DONE      goal reached

The planner's view of each step is published on /vla/debug_image (RViz).

Parameters:
  goal_x, goal_y   goal in world coordinates (m); the robot starts at (0, 2)
  instruction      optional language preference passed to VAMOS
  server           planning server URL (default http://127.0.0.1:8765)
  speed            forward speed while following (m/s, max 0.5)
"""
import base64
import io
import json
import math
import threading
import urllib.request

import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from PIL import Image as PILImage
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import Image

from ugv_nodes.dataset_logger import image_to_numpy, quaternion_to_rpy

LOOKAHEAD = 0.8       # pure pursuit: aim at the path point this far ahead (m)
WAYPOINT_DONE = 0.5   # replan when this close to the last waypoint (m)
FOLLOW_TIMEOUT = 25.0  # replan after this long on one path (s, sim time)
STUCK_TIME = 5.0      # replan if we moved less than STUCK_DIST in this long (s)
STUCK_DIST = 0.15
SETTLE_TIME = 1.0     # wait after stopping before taking the snapshot (s)


def wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


class VlaNavigator(Node):
    def __init__(self):
        super().__init__('vla_navigator')
        self.goal = (self.declare_parameter('goal_x', 9.0).value,
                     self.declare_parameter('goal_y', 0.0).value)
        self.instruction = self.declare_parameter('instruction', '').value
        self.server = self.declare_parameter('server', 'http://127.0.0.1:8765').value
        self.speed = self.declare_parameter('speed', 0.4).value
        self.arrive_radius = self.declare_parameter('arrive_radius', 1.0).value

        self.rgb = self.depth = self.odom = None
        self.create_subscription(Image, '/camera/image_raw', lambda m: setattr(self, 'rgb', m), 2)
        self.create_subscription(Image, '/depth_camera/depth', lambda m: setattr(self, 'depth', m), 2)
        self.create_subscription(Odometry, '/ground_truth/odom', lambda m: setattr(self, 'odom', m), 10)
        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.debug_pub = self.create_publisher(Image, '/vla/debug_image', 1)

        self.state = 'SETTLE'
        self.state_since = self.now()
        self.plan_result = None      # filled in by the planning thread
        self.path = []               # world waypoints being followed
        self.turn_target = 0.0
        self.progress = (self.state_since, None)  # (time, xy) for stuck detection
        self.create_timer(0.1, self.step)
        self.get_logger().info(f'Goal ({self.goal[0]:.1f}, {self.goal[1]:.1f}), server {self.server}'
                               + (f', instruction "{self.instruction}"' if self.instruction else ''))

    # --- helpers -------------------------------------------------------------
    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def pose(self):
        p = self.odom.pose.pose
        roll, pitch, yaw = quaternion_to_rpy(p.orientation)
        return {'x': p.position.x, 'y': p.position.y, 'z': p.position.z,
                'roll': roll, 'pitch': pitch, 'yaw': yaw}

    def drive(self, v=0.0, w=0.0):
        msg = Twist()
        msg.linear.x, msg.angular.z = float(v), float(w)
        self.cmd_pub.publish(msg)

    def set_state(self, state, why=''):
        self.state, self.state_since = state, self.now()
        self.get_logger().info(f'-> {state}' + (f': {why}' if why else ''))

    # --- talking to the planning server (runs in a background thread) --------
    def request_plan(self, rgb, depth, pose):
        try:
            body = json.dumps({
                'rgb': base64.b64encode(rgb.tobytes()).decode(), 'rgb_shape': rgb.shape[:2],
                'depth': base64.b64encode(depth.astype(np.float32).tobytes()).decode(),
                'depth_shape': depth.shape, 'pose': pose, 'goal': self.goal,
                'instruction': self.instruction}).encode()
            req = urllib.request.Request(self.server + '/plan', body,
                                         {'Content-Type': 'application/json'})
            with urllib.request.urlopen(req, timeout=120) as resp:
                self.plan_result = (pose, json.loads(resp.read()))
        except Exception as e:
            self.plan_result = (pose, {'status': 'error', 'error': str(e)})

    def publish_debug(self, png_b64):
        img = np.asarray(PILImage.open(io.BytesIO(base64.b64decode(png_b64))).convert('RGB'))
        msg = Image()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.height, msg.width = img.shape[:2]
        msg.encoding, msg.step = 'rgb8', img.shape[1] * 3
        msg.data = img.tobytes()
        self.debug_pub.publish(msg)

    # --- the state machine, called 10 times per second ------------------------
    def step(self):
        if None in (self.rgb, self.depth, self.odom):
            self.get_logger().info('Waiting for camera, depth and /ground_truth/odom...',
                                   throttle_duration_sec=5.0)
            return
        pose = self.pose()
        xy = np.array([pose['x'], pose['y']])
        if self.state != 'DONE' and np.linalg.norm(xy - self.goal) < self.arrive_radius:
            self.drive()
            self.set_state('DONE', f'goal reached at ({xy[0]:.1f}, {xy[1]:.1f})')
        t = self.now() - self.state_since

        if self.state == 'DONE':
            self.drive()

        elif self.state == 'SETTLE':
            self.drive()
            stamp = self.rgb.header.stamp.sec + self.rgb.header.stamp.nanosec * 1e-9
            if t > SETTLE_TIME and stamp > self.state_since + 0.3:  # an image taken after stopping
                self.plan_result = None
                threading.Thread(target=self.request_plan, daemon=True,
                                 args=(image_to_numpy(self.rgb), image_to_numpy(self.depth), pose)).start()
                self.set_state('PLANNING')

        elif self.state == 'PLANNING':
            self.drive()
            if self.plan_result is None:
                return
            plan_pose, res = self.plan_result
            if res.get('debug_png'):
                self.publish_debug(res['debug_png'])
            status = res.get('status')
            if status == 'ok':
                self.path = [np.array(p) for p in res['waypoints']]
                self.progress = (self.now(), xy)
                cands = res.get('candidates', [])
                self.set_state('FOLLOW', f"{res['source']} path, {len(self.path)} points "
                               f"({sum(c['safe'] for c in cands)}/{len(cands)} candidates safe, "
                               f"{res.get('plan_time', 0):.1f} s)")
            elif status in ('turn', 'blocked'):
                self.turn_target = wrap(plan_pose['yaw'] + res['turn'])
                self.set_state('TURN', f"{status}, turning {math.degrees(res['turn']):.0f} deg")
            elif status == 'arrived':
                self.set_state('DONE', 'planner says arrived')
            else:
                self.get_logger().error(f"Planning server problem: {res.get('error')}. "
                                        'Is vla/serve.sh running? Retrying...')
                self.set_state('SETTLE')

        elif self.state == 'TURN':
            err = wrap(self.turn_target - pose['yaw'])
            if abs(err) < 0.08 or t > 15:
                self.set_state('SETTLE')
            else:
                self.drive(0.0, max(-0.6, min(0.6, 1.5 * err)))

        elif self.state == 'FOLLOW':
            self.follow(pose, xy, t)

    def follow(self, pose, xy, t):
        """Pure pursuit: steer along a circle through a point LOOKAHEAD ahead on the path."""
        if np.linalg.norm(self.path[-1] - xy) < WAYPOINT_DONE or t > FOLLOW_TIMEOUT:
            self.drive()
            return self.set_state('SETTLE', 'end of path, replanning')
        # Stuck detection (e.g. wheels spinning against an unseen obstacle)
        t0, xy0 = self.progress
        if self.now() - t0 > STUCK_TIME:
            if np.linalg.norm(xy - xy0) < STUCK_DIST:
                self.drive()
                return self.set_state('SETTLE', 'not moving, replanning')
            self.progress = (self.now(), xy)
        # Drop waypoints we've passed, then pick the lookahead point
        while len(self.path) > 1 and np.linalg.norm(self.path[0] - xy) < LOOKAHEAD:
            self.path.pop(0)
        target = self.path[0]
        dx, dy = target - xy
        alpha = wrap(math.atan2(dy, dx) - pose['yaw'])   # target direction relative to heading
        if abs(alpha) > 1.0:
            self.drive(0.0, 0.6 if alpha > 0 else -0.6)  # facing away: turn first
        else:
            ld = max(np.hypot(dx, dy), 0.3)
            w = 2 * self.speed * math.sin(alpha) / ld    # pure pursuit curvature * speed
            self.drive(self.speed, max(-1.0, min(1.0, w)))


def main():
    rclpy.init()
    node = VlaNavigator()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if rclpy.ok():
            node.drive()  # stop the robot
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
