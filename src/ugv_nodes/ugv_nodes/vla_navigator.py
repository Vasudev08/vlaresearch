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

The planner's view of each step is published on /vla/debug_image (RViz), and the current
state as JSON on /vla/status (state, reason, goal, distance, instruction) for videos.

Height map: the node also builds a map of the ground from the depth camera and the 3D
lidar while it drives (height_mapper.py) and sends the 21 x 21 patch around the robot with
every plan request. The server uses it when started with --affordance (rules or a learned
model); otherwise it ignores it.

Parameters:
  goal_x, goal_y   goal in world coordinates (m); the robot starts at (0, 2)
  waypoints        optional route to the goal, "x1,y1; x2,y2; ..." (like a map app's
                   route): the robot heads for each in turn (passing within
                   waypoint_radius), then for the goal. VAMOS and the cost map still choose
                   the actual path; the route only stops pure goal-seeking from getting
                   trapped, e.g. in front of a creek whose crossing is off to the side.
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
from collections import deque

import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from PIL import Image as PILImage
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import Image, PointCloud2
from std_msgs.msg import String
from sensor_msgs_py.point_cloud2 import read_points_numpy

from ugv_nodes.dataset_logger import image_to_numpy, quaternion_to_rpy
from ugv_nodes.height_mapper import HeightMapper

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
        self.waypoint_radius = self.declare_parameter('waypoint_radius', 2.5).value
        route = self.declare_parameter('waypoints', '').value
        self.final_goal = self.goal
        self.route = [tuple(float(v) for v in wp.split(',')) for wp in route.split(';') if wp.strip()]
        self.route.append(self.final_goal)
        self.route_i = 0
        self.goal = self.route[0]
        self.blocked_turn = None   # keep turning the same way while everything is blocked
        self.explore = False       # next plan: look for a detour instead of facing the goal

        self.rgb = self.depth = self.odom = None
        self.create_subscription(Image, '/camera/image_raw', lambda m: setattr(self, 'rgb', m), 2)
        self.create_subscription(Image, '/depth_camera/depth', lambda m: setattr(self, 'depth', m), 2)
        self.create_subscription(Odometry, '/ground_truth/odom', self.on_odom, 10)
        self.lidar = None
        self.create_subscription(PointCloud2, '/lidar3d/points', lambda m: setattr(self, 'lidar', m), 2)
        self.mapper = HeightMapper()
        self.odom_history = deque(maxlen=200)     # (time, pose) for the last few seconds
        self.mapped = {'depth': 0.0, 'lidar': 0.0}  # stamp of the last frame added to the map
        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.debug_pub = self.create_publisher(Image, '/vla/debug_image', 1)
        self.status_pub = self.create_publisher(String, '/vla/status', 10)
        self.status_why = ''
        self.create_timer(0.5, self.publish_status)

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
    def on_odom(self, msg):
        self.odom = msg
        self.odom_history.append((stamp(msg), self.pose()))

    def pose_at(self, t):
        """Robot pose at time t (nearest odometry message), or None if we have none close."""
        if not self.odom_history:
            return None
        tp, pose = min(self.odom_history, key=lambda tp: abs(tp[0] - t))
        return pose if abs(tp - t) < 0.06 else None

    def update_map(self):
        """Add any new depth image / lidar scan to the height map, at the pose it was taken."""
        for name, msg in (('depth', self.depth), ('lidar', self.lidar)):
            if msg is None or stamp(msg) <= self.mapped[name]:
                continue
            pose = self.pose_at(stamp(msg))
            if pose is None:
                continue
            self.mapped[name] = stamp(msg)
            if name == 'depth':
                self.mapper.add_depth(image_to_numpy(msg), pose)
            else:
                pts = read_points_numpy(msg, field_names=('x', 'y', 'z'), skip_nans=True)
                self.mapper.add_lidar(pts.astype(np.float32), pose)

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
        self.status_why = why
        self.publish_status()
        self.get_logger().info(f'-> {state}' + (f': {why}' if why else ''))

    def next_waypoint(self, xy):
        """The current (way)point is reached: head for the next one, or stop at the goal."""
        self.drive()
        if self.route_i == len(self.route) - 1:
            return self.set_state('DONE', f'goal reached at ({xy[0]:.1f}, {xy[1]:.1f})')
        self.route_i += 1
        self.goal = self.route[self.route_i]
        self.set_state('SETTLE', f'waypoint {self.route_i}/{len(self.route) - 1} reached, '
                       f'next ({self.goal[0]:.1f}, {self.goal[1]:.1f})')

    def publish_status(self):
        dist = None
        if self.odom is not None:
            p = self.odom.pose.pose.position
            dist = round(math.hypot(self.final_goal[0] - p.x, self.final_goal[1] - p.y), 1)
        msg = String()
        msg.data = json.dumps({'state': self.state, 'why': self.status_why, 'goal': self.final_goal,
                               'goal_dist': dist, 'instruction': self.instruction,
                               'waypoint': self.goal, 'route': self.route, 'route_i': self.route_i})
        self.status_pub.publish(msg)

    # --- talking to the planning server (runs in a background thread) --------
    def request_plan(self, rgb, depth, pose):
        try:
            height, known = self.mapper.patch(pose)
            body = json.dumps({
                'height_map': height.round(3).tolist(), 'known': known.tolist(),
                'rgb': base64.b64encode(rgb.tobytes()).decode(), 'rgb_shape': rgb.shape[:2],
                'depth': base64.b64encode(depth.astype(np.float32).tobytes()).decode(),
                'depth_shape': depth.shape, 'pose': pose, 'goal': self.goal,
                'instruction': self.instruction, 'explore': self.explore}).encode()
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
        self.update_map()
        xy = np.array([pose['x'], pose['y']])
        last = self.route_i == len(self.route) - 1
        if self.state != 'DONE' and np.linalg.norm(xy - self.goal) < (
                self.arrive_radius if last else self.waypoint_radius):
            self.next_waypoint(xy)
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
            # After a 'blocked' turn, the next plan explores (looks for a detour in the new
            # view) instead of turning straight back towards the goal and the obstacle
            self.explore = status == 'blocked'
            if status != 'blocked':
                self.blocked_turn = None
            if status == 'ok':
                self.path = [np.array(p) for p in res['waypoints']]
                self.progress = (self.now(), xy)
                cands = res.get('candidates', [])
                self.set_state('FOLLOW', f"{res['source']} path, {len(self.path)} points "
                               f"({sum(c['safe'] for c in cands)}/{len(cands)} candidates safe, "
                               f"{res.get('plan_time', 0):.1f} s)")
            elif status in ('turn', 'blocked'):
                turn = res['turn']
                if status == 'blocked':
                    # Without this the robot can flip-flop left/right/left forever
                    if self.blocked_turn is None:
                        self.blocked_turn = math.copysign(1.0, turn)
                    turn = self.blocked_turn * abs(turn)
                self.turn_target = wrap(plan_pose['yaw'] + turn)
                self.set_state('TURN', f"{status}, turning {math.degrees(turn):.0f} deg")
            elif status == 'arrived':
                self.next_waypoint(xy)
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


def stamp(msg):
    return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9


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
