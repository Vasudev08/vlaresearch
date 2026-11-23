#!/usr/bin/env python3
"""Collect affordance training data: robots try to drive to cells of the height-map grid.

One worker = one headless Gazebo running one terrain world (made by make_terrains.py)
with a few sensor-free robots, plus a ROS 2 bridge, plus this node. Run many workers in
parallel (collect_all.sh): each Gazebo is single-threaded, so throughput scales with CPU
cores, not with robots per world.

Each robot loops through an episode:

  TELEPORT  jump to a random pose in its own region of the terrain
  SETTLE    wait 1.5 s with zero command; reject the start if it tipped over
  DRIVE     go-to-point controller towards a random cell of the 21 x 21 grid
            (same steering law as vla_navigator's pure pursuit, same speed)
  outcome   success  within 0.3 m of the target
            stuck    moved < 0.1 m and turned < 0.15 rad in the last 3 s
            flipped  |roll| or |pitch| > 60 deg
            timeout  took longer than 2.5x the straight-line time + 8 s
            frozen   (discarded) never moved or turned AND the simulator reports exactly zero
                     velocity while we command motion. A simulation glitch seen under heavy
                     CPU load (not caused by terrain: it happened on flat ground), so it must
                     not become a "stuck" label. The robot is teleported to reset it.
  then      after success: stop briefly and start the next episode from here
            after failure: TELEPORT

Everything is timed with the odometry stamps (simulation time), so results don't depend
on how fast the simulator happens to run.

Height maps are NOT saved here: build_dataset.py cuts them from the known terrain at the
recorded start pose, which is exact and keeps this loop light.

Usage (normally via collect_all.sh, which also sets GZ_PARTITION and ROS_DOMAIN_ID):
  python3 affordance/collect.py --terrain affordance/data/terrains/train_0 --minutes 30
"""
import argparse
import math
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from ros_gz_interfaces.srv import SetEntityPose

sys.path.insert(0, str(Path(__file__).resolve().parent))
from terrain import CELL_XY, GRID, MID, RES, Terrain, robot_to_world, world_to_robot  # noqa: E402

SPEED = 0.4            # m/s, same as vla_navigator
SUCCESS_DIST = 0.3     # m
STUCK_WINDOW = 3.0     # s
FLIP_DEG = 60.0
SETTLE_TIME = 1.5      # s after a teleport
PAUSE_TIME = 0.5       # s between chained episodes
MIN_TARGET_DIST = 1.0  # don't pick cells closer than this (trivially reachable)
CLEARANCE = 3.5        # discard an episode if another robot gets this close (m)

OUTCOMES = {'success': 0, 'stuck': 1, 'flipped': 2, 'timeout': 3}


def quat_to_rpy(q):
    roll = math.atan2(2 * (q.w * q.x + q.y * q.z), 1 - 2 * (q.x ** 2 + q.y ** 2))
    pitch = math.asin(max(-1.0, min(1.0, 2 * (q.w * q.y - q.z * q.x))))
    yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y ** 2 + q.z ** 2))
    return roll, pitch, yaw


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


class Robot:
    """State of one robot's episode loop."""

    def __init__(self, idx, centre, half_region):
        self.idx, self.name = idx, f'r{idx}'
        self.centre, self.half_region = np.array(centre), half_region
        self.state, self.t0 = 'TELEPORT', None
        self.pose = None            # latest (t, x, y, z, roll, pitch, yaw)
        self.pending = None         # teleport service future
        self.ep = None              # current episode record
        self.bad_starts = 0


class Collector(Node):
    def __init__(self, terrain_dir, out_dir, seed, max_episodes):
        super().__init__('affordance_collector')
        meta = dict(np.load(terrain_dir / 'terrain.npz', allow_pickle=True))
        self.terrain = Terrain.from_meta(terrain_dir / 'terrain.npz')
        self.world = terrain_dir.name
        self.rng = np.random.default_rng(seed)
        self.out_dir, self.max_episodes = out_dir, max_episodes
        self.records, self.n_saved, self.chunk = [], 0, 0
        self.counts = {k: 0 for k in list(OUTCOMES) + ['discarded', 'frozen', 'bad_start']}
        self.started = time.time()
        self.debug = False

        half = float(meta['region']) / 2
        self.robots = [Robot(i, c, half) for i, c in enumerate(meta['centres'])]
        self.cmd = {r.name: self.create_publisher(Twist, f'/model/{r.name}/cmd_vel', 10)
                    for r in self.robots}
        # Queue depth 1 = only the newest odometry per robot. With deeper queues, a busy
        # loop served robot r0 first and the others acted on stale poses (bug found 2026-11-19:
        # success rate r0 84% vs r3 45% on the same kind of terrain).
        for r in self.robots:
            self.create_subscription(Odometry, f'/model/{r.name}/gt_odom',
                                     lambda m, r=r: self.on_odom(r, m), 1)
            r.max_gap, r.last_t, r.ok, r.n = 0.0, None, 0, 0
        self.set_pose = self.create_client(SetEntityPose, f'/world/{self.world}/set_pose')

    # --- helpers --------------------------------------------------------------
    def drive(self, r, v=0.0, w=0.0):
        r.last_cmd = (round(v, 2), round(w, 2))
        msg = Twist()
        msg.linear.x, msg.angular.z = float(v), float(w)
        self.cmd[r.name].publish(msg)

    def teleport(self, r):
        """Ask Gazebo to put the robot at a random pose in its region."""
        m = r.half_region - 4.0
        x, y = r.centre + self.rng.uniform(-m, m, 2)
        yaw = self.rng.uniform(-math.pi, math.pi)
        req = SetEntityPose.Request()
        req.entity.name, req.entity.type = r.name, 2   # 2 = MODEL
        req.pose.position.x, req.pose.position.y = float(x), float(y)
        req.pose.position.z = float(self.terrain.height(x, y)) + 0.65
        req.pose.orientation.z, req.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        r.pending = self.set_pose.call_async(req)
        r.state, r.target_xy = 'TELEPORTING', np.array([x, y])

    def too_close(self, r):
        for o in self.robots:
            if o is not r and o.pose is not None:
                if math.hypot(o.pose[1] - r.pose[1], o.pose[2] - r.pose[2]) < CLEARANCE:
                    return True
        return False

    def start_episode(self, r):
        t, x, y, z, roll, pitch, yaw = r.pose
        # random target cell at least MIN_TARGET_DIST away
        while True:
            row, col = self.rng.integers(0, GRID, 2)
            if np.linalg.norm(CELL_XY[row, col]) >= MIN_TARGET_DIST:
                break
        local = CELL_XY[row, col] + self.rng.uniform(-RES / 2, RES / 2, 2)  # anywhere in the cell
        target = robot_to_world(local, (x, y, yaw))
        dist = float(np.linalg.norm(local))
        r.ep = dict(start=np.array([x, y, z, roll, pitch, yaw], np.float32),
                    cell=np.array([row, col], np.int16), target=target.astype(np.float32),
                    t_start=t, timeout=2.5 * dist / SPEED + 8.0, traj=[(x, y)],
                    max_tilt=0.0)
        r.window = [(t, x, y, yaw)]
        r.state, r.t0 = 'DRIVE', t

    def finish(self, r, outcome):
        ep = r.ep
        if self.debug and outcome != 'success':
            t, x, y, z, roll, pitch, yaw = r.pose
            d = world_to_robot(np.array([[x, y]]), ep['start'][[0, 1, 5]])[0]
            tg = world_to_robot(ep['target'][None], ep['start'][[0, 1, 5]])[0]
            self.get_logger().info(
                f'FAIL {outcome} {r.name}: {t - ep["t_start"]:.1f} s, start yaw '
                f'{math.degrees(ep["start"][5]):.0f} -> now {math.degrees(yaw):.0f} deg, moved (robot frame) '
                f'{np.round(d, 2).tolist()}, target {np.round(tg, 1).tolist()}, cmd {r.last_cmd}, '
                f'measured v/w ({r.twist[0]:.2f}, {r.twist[1]:.2f}), odom msgs {len(r.window)} in last 3 s')
        self.drive(r)
        if outcome in ('discarded', 'frozen'):
            self.counts[outcome] += 1
        else:
            self.counts[outcome] += 1
            r.n += 1
            r.ok += outcome == 'success'
            traj_w = np.array(ep['traj'], np.float32)
            self.records.append(dict(
                world=self.world, robot=r.idx, start=ep['start'], cell=ep['cell'],
                target=ep['target'], outcome=OUTCOMES[outcome],
                duration=np.float32(r.pose[0] - ep['t_start']), max_tilt=np.float32(ep['max_tilt']),
                traj=world_to_robot(traj_w, ep['start'][[0, 1, 5]]).astype(np.float32)))
            if len(self.records) >= 200:
                self.save()
        r.ep = None
        if outcome == 'success':
            r.state, r.t0 = 'PAUSE', r.pose[0]
        elif outcome == 'frozen':
            r.state = 'TELEPORT'
        else:
            r.state = 'TELEPORT'

    def explain_stuck(self, r):
        """Debug: why did a robot get stuck without moving?"""
        t, x, y, z, roll, pitch, yaw = r.pose
        wheels = np.array([[0.554, 0.625], [0.554, -0.625], [-0.957, 0.625], [-0.957, -0.625]])
        w = robot_to_world(wheels, (x, y, yaw))
        ground = self.terrain.height(w[:, 0], w[:, 1])
        self.get_logger().info(
            f'STUCK-AT-START {r.name}: cmd {r.last_cmd} measured v/w ({r.twist[0]:.2f}, {r.twist[1]:.2f}) '
            f'tilt r/p ({math.degrees(roll):.0f}, {math.degrees(pitch):.0f}) deg, base z - ground '
            f'{z - self.terrain.height(x, y):.2f} m, ground under wheels FL/FR/RL/RR - ground at origin '
            f'{np.round(ground - self.terrain.height(x, y), 2).tolist()}, '
            f'target {np.round(world_to_robot(r.ep["target"][None], (x, y, yaw))[0], 1).tolist()}')

    def save(self):
        if not self.records:
            return
        self.out_dir.mkdir(parents=True, exist_ok=True)
        recs, self.records = self.records, []
        lens = [len(e['traj']) for e in recs]
        path = self.out_dir / f'{self.world}_s{self.seed_tag}_{self.chunk:04d}.npz'
        np.savez_compressed(
            path, world=self.world,
            robot=np.array([e['robot'] for e in recs], np.int8),
            start=np.stack([e['start'] for e in recs]),
            cell=np.stack([e['cell'] for e in recs]),
            target=np.stack([e['target'] for e in recs]),
            outcome=np.array([e['outcome'] for e in recs], np.int8),
            duration=np.array([e['duration'] for e in recs]),
            max_tilt=np.array([e['max_tilt'] for e in recs]),
            traj=np.concatenate([e['traj'] for e in recs]),
            traj_len=np.array(lens, np.int32))
        self.chunk += 1
        self.n_saved += len(recs)

    def report(self):
        el = time.time() - self.started
        n = sum(self.counts[k] for k in OUTCOMES)
        self.get_logger().info(f'{n} episodes in {el / 60:.1f} min ({n / max(el, 1) * 3600:.0f}/h): '
                               + ', '.join(f'{k} {v}' for k, v in self.counts.items()))
        # Fairness check: every robot should succeed about equally often, and none should
        # go long (in sim time) without a control update (odometry comes at 20 Hz = 0.05 s)
        self.get_logger().info('per robot success / largest control gap: ' + ', '.join(
            f'{r.name} {r.ok}/{r.n} {r.max_gap:.2f}s' for r in self.robots))
        for r in self.robots:
            r.max_gap = 0.0

    # --- the per-robot state machine, run on every odometry message ------------
    def on_odom(self, r, msg):
        p = msg.pose.pose
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        roll, pitch, yaw = quat_to_rpy(p.orientation)
        if r.last_t is not None and r.state == 'DRIVE':
            r.max_gap = max(r.max_gap, t - r.last_t)
        r.last_t = t
        r.pose = (t, p.position.x, p.position.y, p.position.z, roll, pitch, yaw)
        r.twist = (msg.twist.twist.linear.x, msg.twist.twist.angular.z)
        x, y = p.position.x, p.position.y
        tilt = max(abs(roll), abs(pitch))

        if r.state == 'TELEPORT':
            if self.set_pose.service_is_ready():
                self.drive(r)
                self.teleport(r)
        elif r.state == 'TELEPORTING':
            self.drive(r)
            if r.pending.done():
                ok = r.pending.result() is not None and r.pending.result().success
                r.state, r.t0 = ('SETTLE', t) if ok else ('TELEPORT', None)
        elif r.state == 'SETTLE':
            self.drive(r)
            # wait until the odometry shows the new pose, then SETTLE_TIME more
            if np.linalg.norm([x, y] - r.target_xy) > 1.0:
                r.t0 = t
            elif t - r.t0 > SETTLE_TIME:
                if tilt > math.radians(35) or self.too_close(r):
                    self.counts['bad_start'] += 1
                    r.state = 'TELEPORT'
                else:
                    self.start_episode(r)
        elif r.state == 'PAUSE':
            self.drive(r)
            if t - r.t0 > PAUSE_TIME:
                inside = np.all(np.abs([x, y] - r.centre) < r.half_region - 3.0)
                if inside and tilt < math.radians(35) and not self.too_close(r):
                    self.start_episode(r)
                else:
                    r.state = 'TELEPORT'
        elif r.state == 'DRIVE':
            self.step_drive(r, t, x, y, yaw, tilt)

    def step_drive(self, r, t, x, y, yaw, tilt):
        ep = r.ep
        ep['max_tilt'] = max(ep['max_tilt'], tilt)
        if math.hypot(x - ep['traj'][-1][0], y - ep['traj'][-1][1]) > 0.05:
            ep['traj'].append((x, y))
        dx, dy = ep['target'][0] - x, ep['target'][1] - y
        dist = math.hypot(dx, dy)
        # --- outcome checks
        if dist < SUCCESS_DIST:
            return self.finish(r, 'success')
        if tilt > math.radians(FLIP_DEG):
            return self.finish(r, 'flipped')
        if t - ep['t_start'] > ep['timeout']:
            return self.finish(r, 'timeout')
        if np.any(np.abs([x, y] - r.centre) > r.half_region - 0.5) or self.too_close(r):
            return self.finish(r, 'discarded')
        r.window.append((t, x, y, yaw))
        while r.window[0][0] < t - STUCK_WINDOW:
            r.window.pop(0)
        if t - ep['t_start'] > STUCK_WINDOW:
            t0, x0, y0, yaw0 = r.window[0]
            if math.hypot(x - x0, y - y0) < 0.1 and abs(wrap(yaw - yaw0)) < 0.15:
                never_moved = (math.hypot(x - ep['start'][0], y - ep['start'][1]) < 0.05
                               and abs(wrap(yaw - ep['start'][5])) < 0.05)
                zero_twist = abs(r.twist[0]) < 0.005 and abs(r.twist[1]) < 0.005
                return self.finish(r, 'frozen' if never_moved and zero_twist else 'stuck')
        # --- go-to-point controller (pure pursuit to the target itself)
        alpha = wrap(math.atan2(dy, dx) - yaw)
        if abs(alpha) > 0.5:
            self.drive(r, 0.0, 0.8 if alpha > 0 else -0.8)       # turn in place first
        else:
            w = 2 * SPEED * math.sin(alpha) / max(dist, 0.3)
            self.drive(r, SPEED, max(-1.0, min(1.0, w)))


def start_sim(terrain_dir, n_robots, log):
    """Start headless Gazebo + the ROS bridge for this world. Returns the processes."""
    world = terrain_dir.name
    gz = subprocess.Popen(['gz', 'sim', '-s', '-r', 'world.sdf'], cwd=terrain_dir,
                          stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    topics = [f'/world/{world}/set_pose@ros_gz_interfaces/srv/SetEntityPose']
    for i in range(n_robots):
        topics += [f'/model/r{i}/cmd_vel@geometry_msgs/msg/Twist]gz.msgs.Twist',
                   f'/model/r{i}/gt_odom@nav_msgs/msg/Odometry[gz.msgs.Odometry']
    bridge = subprocess.Popen(['ros2', 'run', 'ros_gz_bridge', 'parameter_bridge'] + topics,
                              stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    return [gz, bridge]


def stop(procs):
    for p in procs:
        try:
            os.killpg(p.pid, signal.SIGINT)
        except ProcessLookupError:
            pass
    for p in procs:
        try:
            p.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--terrain', type=Path, required=True)
    ap.add_argument('--out', type=Path, default=Path(__file__).resolve().parent / 'data' / 'episodes')
    ap.add_argument('--minutes', type=float, default=10.0, help='wall-clock time to collect for')
    ap.add_argument('--episodes', type=int, default=0, help='stop after this many (0 = no limit)')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--debug', action='store_true', help='explain episodes stuck at the start')
    args = ap.parse_args()

    terrain_dir = args.terrain.resolve()
    n_robots = int(np.load(terrain_dir / 'terrain.npz')['n_robots'])
    args.out.mkdir(parents=True, exist_ok=True)
    log = open(args.out / f'{terrain_dir.name}_s{args.seed}.log', 'w')
    print(f'[{terrain_dir.name} seed {args.seed}] GZ_PARTITION={os.environ.get("GZ_PARTITION")} '
          f'ROS_DOMAIN_ID={os.environ.get("ROS_DOMAIN_ID")}', flush=True)
    procs = start_sim(terrain_dir, n_robots, log)
    rclpy.init()
    node = Collector(terrain_dir, args.out, args.seed, args.episodes)
    node.seed_tag = args.seed
    node.debug = args.debug
    node.create_timer(60.0, node.report)
    end = time.time() + args.minutes * 60
    try:
        while rclpy.ok() and time.time() < end:
            rclpy.spin_once(node, timeout_sec=0.5)
            n = sum(node.counts[k] for k in OUTCOMES)
            if args.episodes and n >= args.episodes:
                break
    except KeyboardInterrupt:
        pass
    finally:
        # Stop the simulator first: on Ctrl+C ROS 2 has already shut down, so the
        # ROS calls below may fail, and they must not leave Gazebo running.
        stop(procs)
        node.save()
        try:
            node.report()
            node.destroy_node()
        except Exception:
            pass
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
