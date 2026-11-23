#!/usr/bin/env python3
"""Turn a demo rosbag (scripts/record_demo.sh) into one 1920x1080 MP4 with every view.

Layout:
  +---------------------------------------------------------------------------------+
  | instruction, robot state, distance to goal, time                                |
  +--------------------------+--------------------------+---------------------------+
  | chase camera (3rd person)| map: overhead camera,    | robot camera (what VAMOS  |
  |                          | path driven, goal        | sees)                     |
  +-----------------------------------------+---------------------------------------+
  | VLA plan: VAMOS candidate paths +       | depth camera (colour = distance)      |
  | chosen path, top-down cost map          |                                       |
  +-----------------------------------------+---------------------------------------+
If the bag has /event_camera/event_image (sim started with EVENT=1 scripts/run.sh), the
event camera view replaces the depth camera panel. If it also has the raw events
(/event_camera/events), the bottom row has three panels: VLA plan | event camera without
ego-motion compensation | WITH ego-motion compensation (scripts/ego_motion.py, Part B:
each event labelled moving on its own / explained by the robot's motion).

Usage:
  python3 scripts/render_demo.py bags/demo_NAME [--speed 2] [--world offroad] [--out demo.mp4]

--speed 2 plays the run twice as fast (planning pauses are long in real time). Frames
follow the recording's clock, so the video shows the run as it happened.
"""
import argparse
import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np
import rosbag2_py
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message

ROOT = Path(__file__).resolve().parent.parent
W, H = 1920, 1080
HEADER = 120
FONT = cv2.FONT_HERSHEY_SIMPLEX
STATE_TEXT = {'SETTLE': 'stopping to look', 'PLANNING': 'VAMOS is planning...',
              'FOLLOW': 'driving the chosen path', 'TURN': 'turning towards the goal',
              'DONE': 'GOAL REACHED'}


def to_bgr(msg):
    a = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.width, -1)[..., :3]
    return cv2.cvtColor(a, cv2.COLOR_RGB2BGR) if msg.encoding.startswith('rgb') else a.copy()


def fit(img, w, h):
    """Resize to fit inside w x h, centred on black."""
    out = np.zeros((h, w, 3), np.uint8)
    if img is None:
        return out
    s = min(w / img.shape[1], h / img.shape[0])
    r = cv2.resize(img, (int(img.shape[1] * s), int(img.shape[0] * s)), interpolation=cv2.INTER_AREA)
    y, x = (h - r.shape[0]) // 2, (w - r.shape[1]) // 2
    out[y:y + r.shape[0], x:x + r.shape[1]] = r
    return out


def label(img, text):
    (tw, th), _ = cv2.getTextSize(text, FONT, 0.6, 1)
    cv2.rectangle(img, (0, 0), (tw + 14, th + 14), (0, 0, 0), -1)
    cv2.putText(img, text, (7, th + 7), FONT, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def event_panel(msg, w, h):
    """Event camera view (event_visualizer: white, blue = ON, red = OFF), scaled up with
    nearest-neighbour so single-pixel events stay sharp instead of blurring away."""
    img = np.zeros((h, w, 3), np.uint8)
    if msg is not None:
        ev = to_bgr(msg)
        s = min(w / ev.shape[1], (h - 30) / ev.shape[0])
        r = cv2.resize(ev, (int(ev.shape[1] * s), int(ev.shape[0] * s)), interpolation=cv2.INTER_NEAREST)
        y, x = (h - 30 - r.shape[0]) // 2, (w - r.shape[1]) // 2
        img[y:y + r.shape[0], x:x + r.shape[1]] = r
        n = int(np.count_nonzero((ev != 255).any(axis=2)))
        cv2.putText(img, f'{n} active pixels', (w - 190, h - 10), FONT, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(img, 'blue = got brighter (ON)   red = got darker (OFF)', (10, h - 10), FONT, 0.5,
                (255, 255, 255), 1, cv2.LINE_AA)
    return img


def depth_panel(msg, w, h):
    d = np.frombuffer(msg.data, np.float32).reshape(msg.height, msg.width)
    ok = np.isfinite(d) & (d > 0)
    v = np.clip(np.where(ok, d, 0) / 15.0, 0, 1)
    col = cv2.applyColorMap((255 - v * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    col[~ok] = 0
    img = fit(col, w, h)
    # colour scale
    for i in range(200):
        c = cv2.applyColorMap(np.array([[255 - int(i / 199 * 255)]], np.uint8), cv2.COLORMAP_TURBO)[0, 0]
        cv2.line(img, (w - 230 + i, h - 30), (w - 230 + i, h - 18), c.tolist(), 1)
    cv2.putText(img, '0 m', (w - 236, h - 36), FONT, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(img, '15 m', (w - 50, h - 36), FONT, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def compensated_panel(em, cam, traj, ev, depth_t, depths, t_ref, w, h, window=0.1, shown=0.033):
    """The same events as the event camera panel, labelled with ego-motion compensation.

    em = the scripts/ego_motion.py module. The time surface uses `window` s of events;
    the last `shown` s (= the 33 ms of the event camera panel) are drawn: green = moving
    on its own, grey = explained by the robot's own motion, light = unsure, blue = sky.
    """
    i0, i1 = np.searchsorted(ev['t'], [t_ref - window, t_ref])
    win = {k: a[i0:i1] for k, a in ev.items()}
    img = np.full((cam.h, cam.w, 3), 255, np.uint8)
    n_moving = n_all = 0
    if len(win['t']):
        lab = em.classify(cam, traj, depths[em.nearest(depth_t, t_ref)], win, t_ref)
        j0 = np.searchsorted(win['t'], t_ref - shown)
        x, y = win['x'][j0:].astype(int), win['y'][j0:].astype(int)
        el = lab[y, x]
        col = {em.SKY: (240, 225, 205), em.UNKNOWN: (220, 220, 220), em.STATIC: (150, 150, 150),
               em.MOVING: (0, 170, 0)}
        for k in (em.SKY, em.UNKNOWN, em.STATIC, em.MOVING):          # moving drawn on top
            m = el == k
            img[y[m], x[m]] = col[k]
        n_moving, n_all = int(np.sum(el == em.MOVING)), int(np.sum(el != em.SKY))
    # 240x180 -> fit w x h, nearest so single events stay sharp
    s = min(w / cam.w, (h - 30) / cam.h)
    r = cv2.resize(img, (int(cam.w * s), int(cam.h * s)), interpolation=cv2.INTER_NEAREST)
    out = np.zeros((h, w, 3), np.uint8)
    oy, ox = (h - 30 - r.shape[0]) // 2, (w - r.shape[1]) // 2
    out[oy:oy + r.shape[0], ox:ox + r.shape[1]] = r
    cv2.putText(out, 'green = moving on its own   grey = robot\'s own motion', (10, h - 10), FONT, 0.5,
                (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(out, f'{n_moving}/{n_all} moving', (w - 150, h - 10), FONT, 0.5, (120, 255, 120), 1, cv2.LINE_AA)
    return out


class MapView:
    """Overhead camera image + the path driven + the goal, drawn in pixel coordinates."""

    def __init__(self, world):
        self.cam_z, self.f = None, None
        try:
            root = ET.parse(world).getroot()
            m = root.find(".//model[@name='overview_camera']")
            self.cam_z = float(m.find('pose').text.split()[2])
            s = m.find('.//sensor/camera')
            self.f = float(s.find('image/width').text) / 2 / math.tan(float(s.find('horizontal_fov').text) / 2)
            self.size = int(s.find('image/width').text)
        except Exception:
            pass

    def px(self, x, y, z):
        d = self.cam_z - z
        return int(self.size / 2 + self.f * x / d), int(self.size / 2 - self.f * y / d)

    def draw(self, img, path, goal):
        if img is None or self.cam_z is None:
            return img
        img = img.copy()
        if len(path) > 1:
            pts = np.array([self.px(*p) for p in path], np.int32)
            cv2.polylines(img, [pts], False, (0, 220, 255), 3, cv2.LINE_AA)
        if goal is not None and path:
            gx, gy = self.px(goal[0], goal[1], path[-1][2])
            cv2.drawMarker(img, (gx, gy), (255, 0, 255), cv2.MARKER_STAR, 28, 3)
        if path:
            cv2.circle(img, self.px(*path[-1]), 9, (255, 80, 40), -1)
        return img


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('bag', type=Path)
    ap.add_argument('--out', type=Path, default=None)
    ap.add_argument('--fps', type=float, default=10.0)
    ap.add_argument('--speed', type=float, default=1.0, help='2 = twice as fast as real time')
    ap.add_argument('--title', default='VAMOS vision-language navigation on a UGV',
                    help='e.g. "VAMOS + learned affordance model" for a run with --affordance <model.onnx>')
    ap.add_argument('--world', type=Path, default=Path('demo'),
                    help='world of the recording (for the map overlay): demo, offroad or a .sdf path')
    args = ap.parse_args()
    out = args.out or args.bag.with_suffix('.mp4')
    if '/' not in str(args.world) and not str(args.world).endswith('.sdf'):    # --world offroad
        args.world = ROOT / 'src/ugv_sim/worlds' / f'{args.world}_world.sdf'

    if not (args.bag / 'metadata.yaml').exists():
        raise SystemExit(f'{args.bag} has no metadata.yaml (recording was cut off). Fix it with:\n'
                         f'  ros2 bag reindex {args.bag} -s mcap')
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(args.bag)), rosbag2_py.ConverterOptions('', ''))
    types = {t.name: get_message(t.type) for t in reader.get_all_topics_and_types()}
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*'mp4v'), args.fps, (W, H))
    mapview = MapView(args.world)
    has_events = '/event_camera/event_image' in types
    has_raw = '/event_camera/events' in types
    if has_raw:
        # ego-motion compensation needs all raw events, poses and depth images up front
        import ego_motion as em          # scripts/ego_motion.py
        event_world = args.world.with_name(args.world.name.replace('_world.sdf', '_event_world.sdf'))
        cam = em.Camera(event_world if event_world.exists() else args.world)
        print('loading raw events, poses and depth for ego-motion compensation...')
        ev, odom, (depth_t, depths), _ = em.load(args.bag, cam)
        traj = em.Trajectory(*odom, cam.offset)
        ev_sim_t = None                  # sim time of the latest event camera frame

    latest, status, path = {}, {}, []
    t0, frame_k, n_frames = None, 0, 0
    dirty = True
    cache = {}

    def frame(t_ns):
        nonlocal dirty
        if dirty:
            for k in ('/chase_camera/image', '/overview_camera/image', '/camera/image_raw', '/vla/debug_image'):
                cache[k] = to_bgr(latest[k]) if k in latest else None
            cache['depth'] = depth_panel(latest['/depth_camera/depth'], 640, 480) \
                if '/depth_camera/depth' in latest else np.zeros((480, 640, 3), np.uint8)
            if has_events:
                cache['events'] = event_panel(latest.get('/event_camera/event_image'), 640, 480)
            if has_raw and ev_sim_t is not None:
                cache['comp'] = compensated_panel(em, cam, traj, ev, depth_t, depths, ev_sim_t, 640, 480)
            dirty = False
        img = np.zeros((H, W, 3), np.uint8)
        # header
        img[:HEADER] = (40, 32, 28)
        cv2.putText(img, args.title, (20, 34), FONT, 0.8, (200, 220, 255), 2, cv2.LINE_AA)
        instr = status.get('instruction') or '(no instruction: plain goal-directed navigation)'
        cv2.putText(img, f'Instruction: "{instr}"', (20, 72), FONT, 0.85, (255, 255, 255), 2, cv2.LINE_AA)
        st = status.get('state', '')
        line = f"{STATE_TEXT.get(st, st)}"
        if status.get('why'):
            line += f"  ({status['why'][:80]})"
        cv2.putText(img, line, (20, 106), FONT, 0.65, (120, 255, 160) if st == 'DONE' else (180, 230, 255),
                    1, cv2.LINE_AA)
        info = f"goal {status['goal_dist']:.1f} m away   t = {(t_ns - t0) / 1e9:5.1f} s" \
            if status.get('goal_dist') is not None else f't = {(t_ns - t0) / 1e9:5.1f} s'
        if args.speed != 1:
            info += f'   ({args.speed:g}x speed)'
        cv2.putText(img, info, (W - 520, 106), FONT, 0.65, (255, 255, 255), 1, cv2.LINE_AA)
        # top row
        img[HEADER:HEADER + 480, 0:640] = label(fit(cache['/chase_camera/image'], 640, 480), 'Chase camera')
        mv = mapview.draw(cache['/overview_camera/image'], path, status.get('goal'))
        img[HEADER:HEADER + 480, 640:1280] = label(fit(mv, 640, 480), 'Map: path driven (yellow), goal (pink star)')
        img[HEADER:HEADER + 480, 1280:1920] = label(fit(cache['/camera/image_raw'], 640, 480),
                                                    'Robot camera (VAMOS input)')
        # bottom row
        y = HEADER + 480
        plan_text = 'VLA plan: candidates (green ok / red rejected), chosen (yellow), cost map'
        if has_raw:                              # three panels of 640
            img[y:y + 480, 0:640] = label(fit(cache['/vla/debug_image'], 640, 480), 'VLA plan (VAMOS + cost map)')
            img[y:y + 480, 640:1280] = label(cache['events'].copy(), 'Event camera, raw (33 ms)')
            comp = cache.get('comp', np.zeros((480, 640, 3), np.uint8))
            img[y:y + 480, 1280:1920] = label(comp.copy(), 'Event camera, ego-motion compensated')
        else:                                    # two panels of 960
            img[y:y + 480, 0:960] = label(fit(cache['/vla/debug_image'], 960, 480), plan_text)
            other = event_panel(latest.get('/event_camera/event_image'), 960, 480) if has_events \
                else depth_panel(latest['/depth_camera/depth'], 960, 480) if '/depth_camera/depth' in latest \
                else np.zeros((480, 960, 3), np.uint8)
            img[y:y + 480, 960:1920] = label(other, 'Event camera (33 ms of events)' if has_events else 'Depth camera')
        return img

    while reader.has_next():
        topic, data, t = reader.read_next()
        if topic not in types or topic in ('/event_camera/events', '/lidar3d/points', '/imu'):
            continue                     # not drawn (raw events: preloaded above if needed)
        if t < 946_684_800 * 10**9:
            # stamped before 2000: junk index entries from a recorder that was killed hard
            # and then repaired with `ros2 bag reindex`; a real recording can't have them
            continue
        if t0 is None:
            t0 = t
        # emit frames up to this message's time
        while t0 + frame_k / args.fps * args.speed * 1e9 <= t:
            if latest:
                writer.write(frame(t0 + frame_k / args.fps * args.speed * 1e9))
                n_frames += 1
            frame_k += 1
        msg = deserialize_message(data, types[topic])
        if topic == '/vla/status':
            status = json.loads(msg.data)
        elif topic == '/ground_truth/odom':
            p = msg.pose.pose.position
            if not path or math.hypot(p.x - path[-1][0], p.y - path[-1][1]) > 0.2:
                path.append((p.x, p.y, p.z))
        else:
            latest[topic] = msg
            dirty = True
            if has_raw and topic == '/event_camera/event_image':
                ev_sim_t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
    # hold the last frame for 3 s
    if latest:
        last = frame(t0 + frame_k / args.fps * args.speed * 1e9)
        for _ in range(int(3 * args.fps)):
            writer.write(last)
            n_frames += 1
    writer.release()
    print(f'wrote {out}: {n_frames} frames, {n_frames / args.fps:.0f} s at {args.fps:g} fps')


if __name__ == '__main__':
    main()
