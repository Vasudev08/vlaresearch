#!/usr/bin/env python3
"""Ego-motion compensation for the simulated event camera (offline, on a demo rosbag).

The problem: while the robot drives, every edge in the scene slides across the image and
fires events, so the few events from a moving person are buried. Those "ego-motion" events
are predictable if we know (1) how the camera moved and (2) how far away each pixel is.
In the sim we know both exactly: /ground_truth/odom and the depth camera (same pose and
field of view as the event camera, only a different resolution).

Part A, motion-compensated event image ("warping"):
  For a short window of events, move every event to where its scene point would appear at
  ONE reference time (the end of the window):
      pixel + depth -> 3D point in the camera -> world (camera pose at the event's time)
      -> camera at the reference time -> pixel
  Static scenery then stacks up into sharp edges (like image stabilization); things that
  moved on their own don't line up. Sharpness is measured as the variance of the
  event-count image ("contrast", as in contrast maximization): higher = sharper.

Part B, which events come from things that move on their own:
  Warping needs a smear to collapse, and at slow speeds there is none (each bit of texture
  fires once). Part B instead compares, per pixel, the MEASURED motion of the edge that
  fired with the motion the robot's own movement PREDICTS there:
    measured:  time surface (latest event time per pixel); a plane fitted to it over a 5x5
               patch slopes towards later times, the slope gives the edge's direction and
               speed ("normal flow": only motion across an edge is visible, not along it)
    predicted: where depth + pose say a static point at that pixel moves (ego-motion flow)
  Agree -> static (ego-motion). Disagree -> moving on its own. Sky (no depth) is kept apart
  (moving clouds are not obstacles). Scored against the true positions of the people
  (Gazebo actors, read from the world file and projected into the event camera).

Needs a bag recorded with the raw events (scripts/record_demo.sh with EVENT=1 sim), e.g.:
  python3 scripts/ego_motion.py bags/demo_event_walkers2
writes bags/demo_event_walkers2_egomotion.mp4

Camera conventions (Gazebo): the camera looks along +x of its frame, +y is left, +z is up.
Image pixel u grows to the right (-y), v grows downwards (-z). Depth images hold the
distance along +x (planar depth), not the ray length.
"""
import argparse
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np
import rosbag2_py
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message
from scipy.spatial.transform import Rotation, Slerp

ROOT = Path(__file__).resolve().parent.parent
FONT = cv2.FONT_HERSHEY_SIMPLEX
FAR = 1000.0          # depth used for the sky / out of range (m): far = only rotation moves it


# ----------------------------------------------------------------------------- camera model
class Camera:
    """Pinhole model of the event camera (240x180, 60 deg) and its mount on the robot."""

    def __init__(self, world):
        root = ET.parse(world).getroot()
        robot = root.find(".//model[@name='vehicle_blue']")
        chassis = robot.find("link[@name='chassis']")
        sensor = chassis.find("sensor[@name='event_source_camera']")
        cam = sensor.find('camera')
        self.w = int(cam.find('image/width').text)
        self.h = int(cam.find('image/height').text)
        hfov = float(cam.find('horizontal_fov').text)
        self.f = (self.w / 2) / math.tan(hfov / 2)          # focal length in pixels
        self.cx, self.cy = self.w / 2, self.h / 2
        # /ground_truth/odom is the pose of the MODEL frame. The camera is at
        # model -> chassis link pose -> sensor pose (both without rotation here).
        c = [float(v) for v in chassis.find('pose').text.split()]
        s = [float(v) for v in sensor.find('pose').text.split()]
        assert not any(c[3:]) and not any(s[3:]), 'camera mount with rotation not handled'
        self.offset = np.array(c[:3]) + np.array(s[:3])     # camera position in the model frame

    def backproject(self, u, v, depth):
        """Pixels + planar depth -> 3D points in the camera frame (N x 3)."""
        return np.stack([depth, -(u - self.cx) * depth / self.f, -(v - self.cy) * depth / self.f], -1)

    def project(self, p):
        """3D points in the camera frame -> pixels (u, v) and a mask of points in front."""
        x = p[:, 0]
        ok = x > 0.05
        xs = np.where(ok, x, 1.0)
        return self.cx - self.f * p[:, 1] / xs, self.cy - self.f * p[:, 2] / xs, ok


# ------------------------------------------------------------------------- camera poses
class Trajectory:
    """Camera pose in the world at any time, interpolated from /ground_truth/odom."""

    def __init__(self, t, pos, quat, offset):
        self.t = t
        self.pos = pos
        self.rot = Rotation.from_quat(quat)                  # (x, y, z, w) like ROS
        self.slerp = Slerp(t, self.rot)
        self.offset = offset

    def at(self, t):
        """Camera rotation (Rotation, N) and position (N x 3) in the world at times t."""
        t = np.clip(np.atleast_1d(t), self.t[0], self.t[-1])
        rot = self.slerp(t)
        pos = np.stack([np.interp(t, self.t, self.pos[:, k]) for k in range(3)], -1)
        return rot, pos + rot.apply(self.offset)            # model origin -> camera position

    def speed(self, t, h=0.05):
        """Camera speed (m/s) and turn rate (rad/s) around time t."""
        (r0, p0), (r1, p1) = self.at(t - h), self.at(t + h)
        return (np.linalg.norm(p1 - p0) / (2 * h),
                (r0[0].inv() * r1[0]).magnitude() / (2 * h))


# --------------------------------------------------------------------------------- warp
def warp(cam, traj, depth, ev, t_ref):
    """Move events to where their scene points appear at t_ref (assuming a static world).

    ev: dict of numpy arrays x, y, t (s). depth: planar depth image at the event resolution.
    Returns warped pixel coordinates u, v and a mask of events that could be warped.
    """
    d = np.where(np.isfinite(depth) & (depth > 0), depth, FAR)
    # An event on an object's outline often sits on the background side of the border
    # (e.g. the sky next to a tree). The edge belongs to the object in front, so use the
    # nearest depth in the 3x3 neighbourhood (erode = local minimum).
    d = cv2.erode(d, np.ones((3, 3), np.uint8))[ev['y'], ev['x']]
    p_cam = cam.backproject(ev['x'].astype(float), ev['y'].astype(float), d)
    rot_e, pos_e = traj.at(ev['t'])                          # camera pose at each event's time
    p_world = rot_e.apply(p_cam) + pos_e
    rot_r, pos_r = traj.at(t_ref)                            # camera pose at the reference time
    p_ref = rot_r[0].inv().apply(p_world - pos_r[0])
    u, v, ok = cam.project(p_ref)
    return u, v, ok


def count_image(cam, u, v, mask=None):
    """Number of events per pixel (events rounded to the nearest pixel)."""
    ui, vi = np.round(u).astype(int), np.round(v).astype(int)
    ok = (ui >= 0) & (ui < cam.w) & (vi >= 0) & (vi < cam.h)
    if mask is not None:
        ok &= mask
    img = np.zeros((cam.h, cam.w), np.float32)
    np.add.at(img, (vi[ok], ui[ok]), 1)
    return img


def contrast(cam, u, v, mask=None):
    """Sharpness of a set of events: variance of their count image (contrast maximization).

    Each event is split over its 4 nearest pixels (sub-pixel accurate) and the image is
    blurred a little, so a shift by a fraction of a pixel isn't punished as 'less sharp'.
    """
    if mask is not None:
        u, v = u[mask], v[mask]
    img = np.zeros((cam.h + 2, cam.w + 2), np.float32)
    u, v = u + 1, v + 1
    m = (u >= 0) & (u < cam.w + 1) & (v >= 0) & (v < cam.h + 1)
    u, v = u[m], v[m]
    u0, v0 = np.floor(u).astype(int), np.floor(v).astype(int)
    a, b = u - u0, v - v0
    for du, dv, w in ((0, 0, (1 - a) * (1 - b)), (1, 0, a * (1 - b)), (0, 1, (1 - a) * b), (1, 1, a * b)):
        np.add.at(img, (v0 + dv, u0 + du), w)
    return float(cv2.GaussianBlur(img[1:-1, 1:-1], (0, 0), 1.0).var())


def draw_events(img_count, pol_img, scale):
    """White background; pixels with events in blue (ON) / red (OFF), darker = more events."""
    h, w = img_count.shape
    out = np.full((h, w, 3), 255, np.uint8)
    k = np.clip(img_count / 4.0, 0, 1)[..., None]            # 4+ events = full colour
    on = np.array([255, 60, 0], float)                       # BGR blue
    off = np.array([0, 40, 255], float)                      # BGR red
    col = np.where(pol_img[..., None] >= 0, on, off)
    out = (255 * (1 - k) + col * k).astype(np.uint8)
    return cv2.resize(out, (w * scale, h * scale), interpolation=cv2.INTER_NEAREST)


def polarity_image(cam, u, v, pol, mask):
    """Per pixel: sum of +1 (ON) / -1 (OFF), to colour the dominant polarity."""
    ui, vi = np.round(u).astype(int), np.round(v).astype(int)
    ok = mask & (ui >= 0) & (ui < cam.w) & (vi >= 0) & (vi < cam.h)
    img = np.zeros((cam.h, cam.w), np.float32)
    np.add.at(img, (vi[ok], ui[ok]), np.where(pol[ok], 1.0, -1.0))
    return img


# ------------------------------------------------------- Part B: static or moving events
def time_surface(cam, ev):
    """Latest event time per pixel (NaN where no event)."""
    T = np.full((cam.h, cam.w), -np.inf)
    np.maximum.at(T, (ev['y'].astype(int), ev['x'].astype(int)), ev['t'])
    T[np.isinf(T)] = np.nan
    return T


def normal_flow(T, t_ref, radius=2, min_pixels=8, max_rms_ms=8.0):
    """Fit a plane t = a*dx + b*dy + c to the time surface around every pixel.

    The plane rises towards where the edge is going: direction (a, b)/|(a, b)|, and the
    edge crosses 1 pixel in |(a, b)| ms, so its speed is 1/|(a, b)| pixels per ms.
    Returns: ok mask, unit direction (nx, ny), speed (px/s).
    All the sums over the (2r+1)^2 patch are done for every pixel at once with filter2D.
    """
    valid = np.isfinite(T)
    w = valid.astype(np.float32)
    tt = np.where(valid, (T - t_ref) * 1000.0, 0.0).astype(np.float32)   # ms, <= 0
    r = np.arange(-radius, radius + 1, dtype=np.float32)
    kx, ky = np.meshgrid(r, r)
    one = np.ones_like(kx)

    def S(img, k):              # sum over the patch of img * k, for every pixel
        return cv2.filter2D(img, -1, k, borderType=cv2.BORDER_CONSTANT)
    n = S(w, one)
    sx, sy = S(w, kx), S(w, ky)
    sxx, syy, sxy = S(w, kx * kx), S(w, ky * ky), S(w, kx * ky)
    st, sxt, syt, stt = S(tt, one), S(tt, kx), S(tt, ky), S(tt * tt, one)

    ok = valid & (n >= min_pixels)
    A = np.stack([np.stack([sxx, sxy, sx], -1), np.stack([sxy, syy, sy], -1),
                  np.stack([sx, sy, n], -1)], -2)[ok]                   # (N, 3, 3)
    b = np.stack([sxt, syt, st], -1)[ok]                                # (N, 3)
    good = np.abs(np.linalg.det(A)) > 1e-3
    x = np.zeros_like(b)
    x[good] = np.linalg.solve(A[good], b[good][..., None])[..., 0]
    sse = np.einsum('ni,nij,nj->n', x, A, x) - 2 * np.einsum('ni,ni->n', x, b) + stt[ok]
    rms = np.sqrt(np.maximum(sse, 0) / n[ok])
    grad = np.hypot(x[:, 0], x[:, 1])                                   # ms per pixel
    # trust only good fits with a clear slope (< 2000 px/s)
    good &= (rms < max_rms_ms) & (grad > 0.5e-3)
    nx = np.zeros(T.shape, np.float32)
    ny = np.zeros(T.shape, np.float32)
    speed = np.zeros(T.shape, np.float32)
    idx = np.flatnonzero(ok)[good]
    nx.flat[idx] = x[good, 0] / grad[good]
    ny.flat[idx] = x[good, 1] / grad[good]
    speed.flat[idx] = 1000.0 / grad[good]                               # px per s
    fit = np.zeros(T.shape, bool)
    fit.flat[idx] = True
    return fit, nx, ny, speed


def ego_flow(cam, traj, depth, t_ref, h=0.01):
    """Predicted image motion (px/s) of a STATIC world point at every pixel, at t_ref."""
    yy, xx = np.mgrid[0:cam.h, 0:cam.w]
    grid = {'x': xx.ravel().astype(np.int16), 'y': yy.ravel().astype(np.int16),
            't': np.full(xx.size, t_ref - h)}
    u, v, ok = warp(cam, traj, depth, grid, t_ref)
    fu = ((u - grid['x']) / h).reshape(cam.h, cam.w)
    fv = ((v - grid['y']) / h).reshape(cam.h, cam.w)
    return fu, fv


UNKNOWN, STATIC, MOVING, SKY = 0, 1, 2, 3


def classify(cam, traj, depth, ev_surface, t_ref, abs_thr=8.0, rel_thr=0.4):
    """Per pixel: UNKNOWN (no reliable fit), STATIC, MOVING or SKY. Also returns the flows.

    MOVING when the measured speed across the edge and the ego-motion prediction of that
    speed differ by more than abs_thr px/s + rel_thr * measured speed.
    Second rule, for events too sparse for a plane fit: where ego-motion predicts (almost)
    no image motion, a static world makes no events at all, so clustered events there
    (>= 3 in the 5x5 patch) are MOVING. When the robot stands still that is every pixel.
    """
    T = time_surface(cam, ev_surface)
    fit, nx, ny, speed = normal_flow(T, t_ref)
    fu, fv = ego_flow(cam, traj, depth, t_ref)
    predicted = fu * nx + fv * ny                     # predicted speed across the same edge
    moving = np.abs(speed - predicted) > abs_thr + rel_thr * speed
    lab = np.full((cam.h, cam.w), UNKNOWN, np.uint8)
    lab[fit & ~moving] = STATIC
    lab[fit & moving] = MOVING
    still = np.hypot(fu, fv) < 3.0                    # px/s
    neighbours = cv2.boxFilter(np.isfinite(T).astype(np.float32), -1, (5, 5), normalize=False)
    lab[(lab == UNKNOWN) & still & np.isfinite(T) & (neighbours >= 3)] = MOVING
    sky = ~(np.isfinite(depth) & (depth > 0) & (depth < 100))
    lab[sky] = SKY
    return lab


# ------------------------------------------------------------- ground truth: the people
class People:
    """Where the Gazebo actors are at any sim time (their scripted, looping trajectories)."""

    HIP_TO_FEET, HIP_TO_HEAD, HALF_WIDTH = 1.0, 0.8, 0.35

    def __init__(self, world):
        self.actors = []
        for a in ET.parse(world).getroot().iter('actor'):
            wps = a.findall('.//trajectory/waypoint')
            t = np.array([float(w.find('time').text) for w in wps])
            p = np.array([[float(v) for v in w.find('pose').text.split()[:3]] for w in wps])
            self.actors.append((a.get('name'), t, p))

    def boxes(self, cam, traj, t, depth):
        """Visible people as (name, u0, v0, u1, v1, distance) in event-camera pixels."""
        rot, pos = traj.at(t)
        out = []
        for name, wt, wp in self.actors:
            tt = t % wt[-1] if wt[-1] > 0 else 0.0     # the script loops (starts at sim time 0)
            c = np.array([np.interp(tt, wt, wp[:, k]) for k in range(3)])
            hw = self.HALF_WIDTH
            corners = np.array([[c[0] + dx, c[1] + dy, c[2] + dz] for dx in (-hw, hw) for dy in (-hw, hw)
                                for dz in (-self.HIP_TO_FEET, self.HIP_TO_HEAD)])
            pc = rot[0].inv().apply(corners - pos[0])
            if (pc[:, 0] < 0.5).any():
                continue
            u, v, _ = cam.project(pc)
            u0, u1 = max(int(u.min()), 0), min(int(np.ceil(u.max())), cam.w - 1)
            v0, v1 = max(int(v.min()), 0), min(int(np.ceil(v.max())), cam.h - 1)
            if u1 <= u0 or v1 <= v0:
                continue
            dist = float(rot[0].inv().apply(c - pos[0])[0])
            # occluded? the person's pixels have depth ~ dist; behind a tree they don't
            d = depth[v0:v1 + 1, u0:u1 + 1]
            if np.mean(np.abs(d - dist) < 0.8) < 0.05:
                continue
            out.append((name, u0, v0, u1, v1, dist))
        return out


# ----------------------------------------------------------------------------- loading
def stamp(msg):
    return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9


def load(bag, cam):
    """Raw events, odometry, depth and robot camera images from the bag, in sim time."""
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(bag)), rosbag2_py.ConverterOptions('', ''))
    types = {t.name: get_message(t.type) for t in reader.get_all_topics_and_types()}
    if '/event_camera/events' not in types:
        raise SystemExit(f'{bag} has no /event_camera/events (record with EVENT=1 scripts/run.sh)')
    topics = ['/event_camera/events', '/ground_truth/odom', '/depth_camera/depth', '/camera/image_raw']
    reader.set_filter(rosbag2_py.StorageFilter(topics=topics))
    ex, ey, et, ep = [], [], [], []
    odom_t, odom_p, odom_q = [], [], []
    depth_t, depths, rgb_t, rgbs = [], [], [], []
    n = 0
    while reader.has_next():
        topic, data, t = reader.read_next()
        if t < 946_684_800 * 10**9:            # junk entries from a hard-killed recorder
            continue
        msg = deserialize_message(data, types[topic])
        if topic == '/event_camera/events':
            k = len(msg.events)
            if k:
                ex.append(np.fromiter((e.x for e in msg.events), np.int16, k))
                ey.append(np.fromiter((e.y for e in msg.events), np.int16, k))
                et.append(np.fromiter((e.t_ns for e in msg.events), np.int64, k))
                ep.append(np.fromiter((e.polarity for e in msg.events), bool, k))
        elif topic == '/ground_truth/odom':
            p, q = msg.pose.pose.position, msg.pose.pose.orientation
            odom_t.append(stamp(msg))
            odom_p.append((p.x, p.y, p.z))
            odom_q.append((q.x, q.y, q.z, q.w))
        elif topic == '/depth_camera/depth':
            d = np.frombuffer(msg.data, np.float32).reshape(msg.height, msg.width)
            # same pose and field of view as the event camera: just resize (nearest: don't
            # blend a near and a far depth into a depth in between)
            depths.append(cv2.resize(d, (cam.w, cam.h), interpolation=cv2.INTER_NEAREST))
            depth_t.append(stamp(msg))
        elif topic == '/camera/image_raw':
            a = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.width, -1)[..., :3]
            rgbs.append(cv2.resize(cv2.cvtColor(a, cv2.COLOR_RGB2BGR), (320, 240), interpolation=cv2.INTER_AREA))
            rgb_t.append(stamp(msg))
        n += 1
        if n % 20000 == 0:
            print(f'  read {n} messages...', flush=True)
    ev = {'x': np.concatenate(ex), 'y': np.concatenate(ey),
          't': np.concatenate(et) * 1e-9, 'p': np.concatenate(ep)}
    order = np.argsort(ev['t'], kind='stable')
    ev = {k: a[order] for k, a in ev.items()}
    o = np.argsort(odom_t)
    odom = (np.array(odom_t)[o], np.array(odom_p)[o], np.array(odom_q)[o])
    keep = np.concatenate([[True], np.diff(odom[0]) > 0])   # Slerp needs increasing times
    odom = tuple(a[keep] for a in odom)
    return ev, odom, (np.array(depth_t), depths), (np.array(rgb_t), rgbs)


def nearest(times, t):
    return int(np.clip(np.searchsorted(times, t), 1, len(times) - 1) - 1
               + (abs(times[min(np.searchsorted(times, t), len(times) - 1)] - t)
                  < abs(times[max(np.searchsorted(times, t) - 1, 0)] - t)))


def label(img, text, y=0):
    (tw, th), _ = cv2.getTextSize(text, FONT, 0.55, 1)
    cv2.rectangle(img, (0, y), (tw + 12, y + th + 12), (0, 0, 0), -1)
    cv2.putText(img, text, (6, y + th + 6), FONT, 0.55, (255, 255, 255), 1, cv2.LINE_AA)


# -------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('bag', type=Path)
    ap.add_argument('--world', type=Path, default=ROOT / 'src/ugv_sim/worlds/demo_walkers_event_world.sdf',
                    help='world of the recording (camera model and mount)')
    ap.add_argument('--window', type=float, default=0.1, help='events per frame (s of sim time)')
    ap.add_argument('--fps', type=float, default=10.0)
    ap.add_argument('--speed', type=float, default=2.0, help='sim seconds per video second')
    ap.add_argument('--label-window', type=float, default=0.05,
                    help='Part B: label the events of the last N s (the time surface uses --window)')
    ap.add_argument('--out', type=Path, default=None)
    args = ap.parse_args()
    out = args.out or args.bag.parent / f'{args.bag.name}_egomotion.mp4'

    cam = Camera(args.world)
    print(f'event camera {cam.w}x{cam.h}, f = {cam.f:.1f} px, mounted at {cam.offset} in the model frame')
    print(f'reading {args.bag} ...')
    ev, odom, (depth_t, depths), (rgb_t, rgbs) = load(args.bag, cam)
    traj = Trajectory(*odom, cam.offset)
    people = People(args.world)
    print(f'{len(people.actors)} people in the world: {", ".join(n for n, _, _ in people.actors)}')
    print(f'{len(ev["t"])} events over {ev["t"][-1] - ev["t"][0]:.1f} s of sim time, '
          f'{len(odom[0])} poses, {len(depths)} depth images')

    S = 2                                                     # panel scale: 240x180 -> 480x360
    PW, PH = cam.w * S, cam.h * S
    W, H, HEADER = PW * 2, PH * 2, 70
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*'mp4v'), args.fps, (W, H + HEADER))
    step = args.speed / args.fps
    t_start, t_end = max(ev['t'][0], odom[0][0]) + args.window, min(ev['t'][-1], odom[0][-1])
    stats = []
    # Part B counts: [all, on a person, labelled moving, labelled moving AND on a person]
    counts = {'driving': np.zeros(4), 'stopped': np.zeros(4)}
    seen = {'driving': [0, 0], 'stopped': [0, 0]}        # person boxes, boxes with >= 5 moving events
    false_px = {'driving': [], 'stopped': []}             # moving events off people, per frame
    COL = {UNKNOWN: (215, 215, 215), STATIC: (120, 120, 120), MOVING: (0, 190, 0), SKY: (235, 215, 190)}
    for t_ref in np.arange(t_start, t_end, step):
        i0, i1 = np.searchsorted(ev['t'], [t_ref - args.window, t_ref])
        win = {k: a[i0:i1] for k, a in ev.items()}
        depth = depths[nearest(depth_t, t_ref)]
        v_lin, v_ang = traj.speed(t_ref)

        # raw: events where they happened
        raw = count_image(cam, win['x'], win['y'])
        raw_pol = polarity_image(cam, win['x'], win['y'], win['p'], np.ones(len(win['x']), bool))
        # Part A: events moved to where they would be at t_ref
        u, v, ok = warp(cam, traj, depth, win, t_ref)
        comp = count_image(cam, u, v, ok)
        comp_pol = polarity_image(cam, u, v, win['p'], ok)
        c_raw = contrast(cam, win['x'].astype(float), win['y'].astype(float))
        c_comp = contrast(cam, u, v, ok)
        stats.append((t_ref, len(win['t']), v_lin, v_ang, c_raw, c_comp))

        # Part B: label the last label-window of events, from a time surface over the window
        lab = classify(cam, traj, depth, win, t_ref)
        j0 = np.searchsorted(win['t'], t_ref - args.label_window)
        lx, ly = win['x'][j0:].astype(int), win['y'][j0:].astype(int)
        elab = lab[ly, lx]
        boxes = people.boxes(cam, traj, t_ref, depth)
        on_person = np.zeros(len(lx), bool)
        for _, u0, v0, u1, v1, _ in boxes:
            inside = (lx >= u0) & (lx <= u1) & (ly >= v0) & (ly <= v1)
            on_person |= inside
            key = 'driving' if v_lin > 0.05 or v_ang > 0.05 else 'stopped'
            seen[key][0] += 1
            seen[key][1] += int(np.sum(inside & (elab == MOVING)) >= 5)
        key = 'driving' if v_lin > 0.05 or v_ang > 0.05 else 'stopped'
        nosky = elab != SKY
        mov = (elab == MOVING) & nosky
        counts[key] += [nosky.sum(), (on_person & nosky).sum(), mov.sum(), (mov & on_person).sum()]
        false_px[key].append(int((mov & ~on_person).sum()))

        img = np.full((H + HEADER, W, 3), 30, np.uint8)
        img[:HEADER] = (40, 32, 28)
        cv2.putText(img, 'Ego-motion compensation: A) warp events to one instant  B) label static / moving',
                    (12, 28), FONT, 0.7, (200, 220, 255), 2, cv2.LINE_AA)
        moving = 'robot driving' if v_lin > 0.05 or v_ang > 0.05 else 'robot stopped'
        cv2.putText(img, f't = {t_ref - t_start:6.1f} s (sim)   {moving}: {v_lin:.2f} m/s, '
                         f'turning {math.degrees(v_ang):5.1f} deg/s   {len(win["t"])} events in '
                         f'{args.window * 1000:.0f} ms', (12, 58), FONT, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        p1 = draw_events(raw, raw_pol, S)
        label(p1, f'Raw events ({args.window * 1000:.0f} ms)   contrast {c_raw:.2f}')
        p2 = draw_events(comp, comp_pol, S)
        gain = c_comp / c_raw if c_raw > 0 else 0
        label(p2, f'Warped to one instant   contrast {c_comp:.2f}  ({gain:.2f}x raw)')
        # Part B panel: every event of the label window, coloured by its label
        p3 = np.full((cam.h, cam.w, 3), 255, np.uint8)
        for k in (SKY, UNKNOWN, STATIC, MOVING):          # moving drawn last, on top
            m = elab == k
            p3[ly[m], lx[m]] = COL[k]
        p3 = cv2.resize(p3, (PW, PH), interpolation=cv2.INTER_NEAREST)
        rgb = cv2.resize(rgbs[nearest(rgb_t, t_ref)], (PW, PH))
        for name, u0, v0, u1, v1, dist in boxes:
            for panel in (p3, rgb):
                cv2.rectangle(panel, (u0 * S, v0 * S), (u1 * S + S - 1, v1 * S + S - 1), (255, 0, 255), 1)
                cv2.putText(panel, f'{name} {dist:.0f} m', (u0 * S, max(v0 * S - 4, 12)), FONT, 0.4,
                            (255, 0, 255), 1, cv2.LINE_AA)
        nm = int(mov.sum())
        label(p3, f'B) moving (green) / static (grey) / unsure (light)   {nm} moving events')
        cv2.putText(p3, 'pink box = true person position (from the world file)', (8, PH - 10), FONT, 0.45,
                    (255, 0, 255), 1, cv2.LINE_AA)
        label(rgb, 'Robot camera (same view), true person boxes')
        img[HEADER:HEADER + PH, :PW] = p1
        img[HEADER:HEADER + PH, PW:] = p2
        img[HEADER + PH:, :PW] = rgb
        img[HEADER + PH:, PW:] = p3
        writer.write(img)
    writer.release()

    s = np.array(stats)
    turning = s[:, 3] > math.radians(4)
    straight = ~turning & (s[:, 2] > 0.05)
    stopped = ~turning & ~straight
    busy = s[:, 1] > 200                                      # enough events to judge sharpness
    print('Part A, sharpness of warped vs raw events (contrast = variance of the event image):')
    for name, m in (('turning', turning & busy), ('driving straight', straight & busy),
                    ('stopped', stopped & busy)):
        if m.any():
            g = s[m, 5] / np.maximum(s[m, 4], 1e-9)
            print(f'  {name:16s}: {m.sum():4d} frames, contrast raw {s[m, 4].mean():.3f} -> warped '
                  f'{s[m, 5].mean():.3f}; sharper in {np.mean(g > 1) * 100:.0f}% of frames, '
                  f'median gain {np.median(g):.2f}x')
    print('Part B, events labelled "moving" vs the true person boxes (sky events left out):')
    for key in ('driving', 'stopped'):
        n_all, n_person, n_mov, n_hit = counts[key]
        if n_all == 0:
            continue
        print(f'  robot {key:8s}: {int(n_all)} events, {n_person / n_all * 100:.1f}% on people '
              f'(= precision if you call every event moving)')
        if n_mov:
            print(f'      labelled moving: {int(n_mov)}; precision {n_hit / n_mov * 100:.1f}% '
                  f'(on a person), recall {n_hit / max(n_person, 1) * 100:.1f}% (of events on people)')
        if seen[key][0]:
            print(f'      visible person boxes: {seen[key][0]}, with >= 5 moving events: '
                  f'{seen[key][1] / seen[key][0] * 100:.0f}%; moving events off people: '
                  f'median {np.median(false_px[key]):.0f} per frame')
    print(f'wrote {out}: {len(stats)} frames')


if __name__ == '__main__':
    main()
