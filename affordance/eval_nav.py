#!/usr/bin/env python3
"""Closed-loop evaluation: drive vla_navigator through fixed scenarios, compare path judges.

For each config (how the planning server judges paths) and each scenario (start -> goal in
ugv_world.sdf), the harness:
  1. starts the planning server (vla/serve.sh ... --affordance X) on its own port
  2. teleports vehicle_blue to the start pose
  3. runs vla_navigator towards the goal (fresh process, so a fresh height map)
  4. watches /ground_truth/odom and records the outcome:
       success   within 1 m of the goal
       flipped   |roll| or |pitch| > 60 deg
       stuck     moved < 0.5 m in the last 60 s of simulated time
       timeout   sim-time or wall-clock limit reached
     plus sim time, distance driven, planning cycles and max tilt.

The simulation runs headless on its own GZ_PARTITION / ROS_DOMAIN_ID (started here unless
--no-sim), so it never touches your normal sim. Results: affordance/data/eval/*.jsonl and a
summary table.

Usage:
  python3 affordance/eval_nav.py                                   # all configs, all scenarios
  python3 affordance/eval_nav.py --configs none rules --scenarios rock trench
  python3 affordance/eval_nav.py --no-vamos     # checker/cost map + arcs only (fast, no GPU)
"""
import argparse
import json
import math
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'affordance' / 'data' / 'eval'

# name: (start x, y, yaw, goal x, y) in ugv_world.sdf. The robot normally spawns at (0, 2).
SCENARIOS = {
    'rock':     (0.0, 2.0, 0.0, 9.0, 0.0),      # box rock in the way on flat ground
    'wall':     (0.0, 2.0, 2.4, -6.5, 6.0),     # around the 3 m wall at (-4, 4)
    'ramp':     (5.0, 0.0, 0.0, 21.0, 0.0),     # up the 17 deg ramp onto the plateau
    'cliff':    (12.0, -3.0, 0.5, 17.0, 10.0),  # goal beyond the plateau's cliff edge
    'hill':     (0.0, 6.0, 1.5708, 0.0, 17.0),  # up the steep (~25 deg) hill
    'boulders': (-6.0, 0.0, 3.1416, -20.0, 0.0),  # through the boulder field
    'trench':   (0.0, -7.0, -1.5708, 0.0, -19.0),  # across the 1 m deep trench
}
CONFIGS = {
    'none': [],                                         # original depth-image checker
    'rules': ['--affordance', 'rules'],                 # rules as a cost map
    'learned': ['--affordance', str(ROOT / 'affordance' / 'models' / 'affordance.onnx')],
}


def sh(cmd, log=None, **kw):
    """Start a command in its own process group (so we can stop all its children)."""
    return subprocess.Popen(['bash', '-c', cmd], stdout=log or subprocess.DEVNULL,
                            stderr=subprocess.STDOUT, start_new_session=True, **kw)


def stop(p, sig=signal.SIGINT, wait=15):
    if p is None or p.poll() is not None:
        return
    try:
        os.killpg(p.pid, sig)
        p.wait(timeout=wait)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def teleport(x, y, yaw):
    z = 2.0 if abs(x) > 6 or abs(y) > 6 else 1.4   # outside the flat spawn area: drop from higher
    req = (f'name: "vehicle_blue", position: {{x: {x}, y: {y}, z: {z}}}, '
           f'orientation: {{z: {math.sin(yaw / 2)}, w: {math.cos(yaw / 2)}}}')
    subprocess.run(['gz', 'service', '-s', '/world/diff_drive/set_pose', '--reqtype', 'gz.msgs.Pose',
                    '--reptype', 'gz.msgs.Boolean', '--timeout', '5000', '--req', req],
                   check=True, capture_output=True)


class Watcher(Node):
    def __init__(self):
        super().__init__('eval_watcher')
        self.pose = None
        self.create_subscription(Odometry, '/ground_truth/odom', self.on_odom, 10)

    def on_odom(self, m):
        p, q = m.pose.pose.position, m.pose.pose.orientation
        roll = math.atan2(2 * (q.w * q.x + q.y * q.z), 1 - 2 * (q.x ** 2 + q.y ** 2))
        pitch = math.asin(max(-1.0, min(1.0, 2 * (q.w * q.y - q.z * q.x))))
        self.pose = (m.header.stamp.sec + m.header.stamp.nanosec * 1e-9, p.x, p.y, roll, pitch)

    def wait(self, cond, timeout):
        end = time.time() + timeout
        while time.time() < end:
            rclpy.spin_once(self, timeout_sec=0.1)
            if cond():
                return True
        return False


def run_scenario(w, name, sc, server_url, args, logdir, tag):
    sx, sy, syaw, gx, gy = sc
    teleport(sx, sy, syaw)
    # wait for the new pose to show up and the robot to settle
    w.wait(lambda: w.pose and math.hypot(w.pose[1] - sx, w.pose[2] - sy) < 1.0, 20)
    t_settle = w.pose[0]
    w.wait(lambda: w.pose[0] - t_settle > 2.0, 30)

    log = open(logdir / f'{tag}_{name}.log', 'w')
    nav = sh(f'ros2 run ugv_nodes vla_navigator --ros-args -p use_sim_time:=true '
             f'-p goal_x:={float(gx)} -p goal_y:={float(gy)} -p server:={server_url}', log)
    t0, wall0 = w.pose[0], time.time()
    hist, dist, max_tilt, outcome = [], 0.0, 0.0, None
    last = w.pose
    while outcome is None:
        rclpy.spin_once(w, timeout_sec=0.2)
        t, x, y, roll, pitch = w.pose
        dist += math.hypot(x - last[1], y - last[2])
        last = w.pose
        max_tilt = max(max_tilt, abs(roll), abs(pitch))
        hist.append((t, x, y))
        while hist and hist[0][0] < t - 60:
            hist.pop(0)
        if math.hypot(x - gx, y - gy) < 1.0:
            outcome = 'success'
        elif max(abs(roll), abs(pitch)) > math.radians(60):
            outcome = 'flipped'
        elif t - t0 > 60 and math.hypot(x - hist[0][1], y - hist[0][2]) < 0.5:
            outcome = 'stuck'
        elif t - t0 > args.sim_limit or time.time() - wall0 > args.wall_limit:
            outcome = 'timeout'
    stop(nav)
    log.close()
    text = (logdir / f'{tag}_{name}.log').read_text()
    return dict(config=tag, scenario=name, outcome=outcome, sim_time=round(w.pose[0] - t0, 1),
                wall_time=round(time.time() - wall0, 1), distance=round(dist, 1),
                final_goal_dist=round(math.hypot(w.pose[1] - gx, w.pose[2] - gy), 1),
                plans=text.count('-> PLANNING'), max_tilt_deg=round(math.degrees(max_tilt), 1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--configs', nargs='+', default=list(CONFIGS), choices=list(CONFIGS))
    ap.add_argument('--scenarios', nargs='+', default=list(SCENARIOS), choices=list(SCENARIOS))
    ap.add_argument('--no-vamos', action='store_true', help='server without VAMOS (arcs only)')
    ap.add_argument('--no-sim', action='store_true', help='use an already running sim')
    ap.add_argument('--sim-limit', type=float, default=240.0, help='simulated seconds per run')
    ap.add_argument('--wall-limit', type=float, default=900.0, help='real seconds per run')
    ap.add_argument('--port', type=int, default=8790)
    ap.add_argument('--name', default=time.strftime('%Y%m%d_%H%M'))
    args = ap.parse_args()

    os.environ.setdefault('GZ_PARTITION', 'aff_eval')
    os.environ.setdefault('ROS_DOMAIN_ID', '90')
    logdir = OUT / args.name
    logdir.mkdir(parents=True, exist_ok=True)
    print(f'GZ_PARTITION={os.environ["GZ_PARTITION"]} ROS_DOMAIN_ID={os.environ["ROS_DOMAIN_ID"]}, '
          f'logs in {logdir}', flush=True)

    sim = None
    if not args.no_sim:
        sim = sh("ros2 launch ugv_sim sim.launch.py rviz:=false gz_args:='-s -r --headless-rendering'",
                 open(logdir / 'sim.log', 'w'), cwd=ROOT)
    rclpy.init()
    w = Watcher()
    results = []
    try:
        if not w.wait(lambda: w.pose is not None, 120):
            sys.exit('No /ground_truth/odom from the simulator after 120 s (see sim.log)')
        for tag in args.configs:
            url = f'http://127.0.0.1:{args.port}'
            server = sh(f'{ROOT}/vla/serve.sh --port {args.port} '
                        + ' '.join(CONFIGS[tag] + (['--no-vamos'] if args.no_vamos else [])),
                        open(logdir / f'{tag}_server.log', 'w'))
            ready = False
            for _ in range(300):
                try:
                    urllib.request.urlopen(url + '/health', timeout=1)
                    ready = True
                    break
                except Exception:
                    if server.poll() is not None:
                        break
                    time.sleep(1)
            if not ready:
                print(f'[{tag}] planning server did not start (see {tag}_server.log)', flush=True)
                stop(server)
                continue
            for name in args.scenarios:
                r = run_scenario(w, name, SCENARIOS[name], url, args, logdir, tag)
                results.append(r)
                with open(logdir / 'results.jsonl', 'a') as f:
                    f.write(json.dumps(r) + '\n')
                print(f"[{tag:7s}] {name:9s} {r['outcome']:8s} sim {r['sim_time']:6.1f} s  "
                      f"wall {r['wall_time']:6.1f} s  {r['plans']:3d} plans  "
                      f"goal dist {r['final_goal_dist']:5.1f} m  tilt {r['max_tilt_deg']:4.1f}",
                      flush=True)
            stop(server)
    finally:
        w.destroy_node()
        rclpy.try_shutdown()
        stop(sim)

    print('\nSummary (successes / runs):')
    for tag in args.configs:
        rs = [r for r in results if r['config'] == tag]
        if rs:
            ok = sum(r['outcome'] == 'success' for r in rs)
            print(f'  {tag:8s} {ok}/{len(rs)}   ' + '  '.join(f"{r['scenario']}:{r['outcome']}" for r in rs))


if __name__ == '__main__':
    main()
