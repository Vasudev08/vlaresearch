"""Turn VAMOS's image-space paths into safe, drivable waypoints for our robot.

This is a simple, hand-written *affordance model* (in VAMOS terms): it checks each
path the planner draws against the depth image and rejects paths whose corridor
hits something too steep or too tall for the robot (log, wall, rock, cliff).
Later a learned model can replace `find_obstacles` + `clearance`.

Frames used here (all in metres):
  camera frame  origin at the camera, x forward, y left, z up (Gazebo's convention)
  base frame    origin at the robot's model origin (0.325 m above the ground),
                x forward, y left, z up
  level frame   base frame rotated by roll and pitch so z points straight up
                (only yaw is left). Slopes and heights are measured here.
  world frame   the simulator's fixed frame, where goals and waypoints live
"""
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

# The cost-map code lives in affordance/ (numpy only), shared with training
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'affordance'))
from costmap import path_cost  # noqa: E402
from terrain import GRID, MID, RES  # noqa: E402

# --- Robot and camera geometry (must match ugv_world.sdf) --------------------
HFOV = 1.047                       # both cameras' horizontal field of view (rad)
CAM_IN_BASE = np.array([0.919, 0.0, 0.325])  # camera in model frame: chassis (-0.151,0,0.175) + (1.07,0,0.15)
BASE_HEIGHT = 0.325                # model origin above the ground on flat terrain
HALF_WIDTH = 1.0                   # corridor half-width: wheels reach 0.93 m from the centre

# --- Checker settings ---------------------------------------------------------
MAX_SLOPE_DEG = 32.0   # steeper surfaces are obstacles (the robot climbs ~26 deg ramps)
MAX_STEP = 0.15        # height jump (m) between neighbouring depth pixels = an edge
MAX_RANGE = 10.0       # ignore depth points further away than this (m)
SUBGOAL_DIST = 6.0     # far goals are replaced by a point this far along the goal direction
DIRECT_DIST = 3.0      # closer than this: skip VAMOS and drive straight if it's clear
MAX_BEARING = 0.45     # goal more than this (rad) off-centre: turn towards it first


def intrinsics(width, height):
    """Pinhole model of a Gazebo camera: focal length f (pixels) and centre."""
    f = width / 2 / math.tan(HFOV / 2)
    return f, width / 2, height / 2


def rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def level_rotation(roll, pitch):
    """Rotation from base frame to level frame (ROS order: R = Rz(yaw) Ry(pitch) Rx(roll))."""
    return rot_y(pitch) @ rot_x(roll)


def depth_to_level_points(depth, roll, pitch):
    """Depth image (H, W) -> 3D points (H, W, 3) in the level frame. inf where no hit."""
    h, w = depth.shape
    f, cx, cy = intrinsics(w, h)
    v, u = np.mgrid[0:h, 0:w].astype(np.float32)
    d = np.where(np.isfinite(depth) & (depth > 0), depth, np.inf)
    cam = np.stack([d, -(u - cx) * d / f, -(v - cy) * d / f], axis=-1)
    base = cam + CAM_IN_BASE
    with np.errstate(invalid='ignore'):  # inf * 0 for sky pixels -> nan, filtered later
        return base @ level_rotation(roll, pitch).T


def level_to_pixel(p_level, roll, pitch, width, height):
    """Level-frame points (N, 3) -> camera pixels (N, 2) and a 'visible' mask."""
    cam = np.atleast_2d(p_level) @ level_rotation(roll, pitch) - CAM_IN_BASE
    f, cx, cy = intrinsics(width, height)
    x = np.maximum(cam[:, 0], 1e-6)
    uv = np.stack([cx - f * cam[:, 1] / x, cy - f * cam[:, 2] / x], axis=-1)
    visible = (cam[:, 0] > 0.3) & (uv[:, 0] >= 0) & (uv[:, 0] < width) & (uv[:, 1] < height)
    return uv, visible


def find_obstacles(points, stride=2):
    """Mark steep or step-like surfaces. Returns (mask at depth resolution, obstacle xy).

    For each pixel we take its neighbours left/right and up/down, build two
    surface directions, and their cross product is the surface normal. Ground
    has a normal pointing up; a wall's normal points sideways.
    """
    p = points[::stride, ::stride]
    du = p[1:-1, 2:] - p[1:-1, :-2]          # left-right neighbour difference
    dv = p[2:, 1:-1] - p[:-2, 1:-1]          # up-down neighbour difference
    centre = p[1:-1, 1:-1]
    with np.errstate(invalid='ignore'):
        n = np.cross(du, dv)
        cos_up = np.abs(n[..., 2]) / (np.linalg.norm(n, axis=-1) + 1e-9)
        valid = np.isfinite(du).all(-1) & np.isfinite(dv).all(-1)
        rng = np.linalg.norm(centre[..., :2], axis=-1)
        steep = cos_up < math.cos(math.radians(MAX_SLOPE_DEG))
        step = (np.abs(du[..., 2]) > MAX_STEP) | (np.abs(dv[..., 2]) > MAX_STEP)
        obstacle = valid & (steep | step) & (rng < MAX_RANGE)

    mask = np.zeros(points.shape[:2], bool)
    small = np.zeros(p.shape[:2], bool)
    small[1:-1, 1:-1] = obstacle
    mask[:small.shape[0] * stride, :small.shape[1] * stride] = \
        np.repeat(np.repeat(small, stride, 0), stride, 1)[:mask.shape[0], :mask.shape[1]]
    xy = centre[obstacle][:, :2]
    if len(xy) > 5000:
        xy = xy[np.linspace(0, len(xy) - 1, 5000).astype(int)]
    return mask, xy


def densify(path_xy, step=0.15):
    """Add points along each segment so no gap is longer than `step` (m)."""
    out = [path_xy[0]]
    for a, b in zip(path_xy[:-1], path_xy[1:]):
        n = max(1, int(np.linalg.norm(b - a) / step))
        out += [a + (b - a) * t for t in np.linspace(0, 1, n + 1)[1:]]
    return np.array(out)


def clearance(path_xy, obstacles_xy):
    """Smallest distance (m) from the path's centre line to any obstacle point."""
    if len(obstacles_xy) == 0:
        return np.inf
    d = np.linalg.norm(densify(path_xy)[:, None, :] - obstacles_xy[None, :, :], axis=-1)
    return float(d.min())


def pixel_path_to_level(path_px, points, rgb_size):
    """Back-project a VAMOS pixel path onto the depth image -> level-frame xy points."""
    sx = points.shape[1] / rgb_size[0]
    sy = points.shape[0] / rgb_size[1]
    out = []
    for u, v in path_px:
        c, r = int(u * sx), int(v * sy)
        patch = points[max(r - 1, 0):r + 2, max(c - 1, 0):c + 2].reshape(-1, 3)
        patch = patch[np.isfinite(patch).all(-1)]
        if len(patch):
            out.append(np.median(patch, axis=0)[:2])
    return out


def arc(curvature, length=4.0, n=20):
    """Points (n, 2) of a constant-curvature arc starting at the robot, heading +x."""
    s = np.linspace(0, length, n)
    if abs(curvature) < 1e-6:
        return np.stack([s, np.zeros_like(s)], -1)
    return np.stack([np.sin(curvature * s) / curvature,
                     (1 - np.cos(curvature * s)) / curvature], -1)


def plan(rgb, depth, pose, goal_xy, vamos_fn=None, instruction='',
         height_map=None, known=None, scorer=None, explore=False):
    """One planning step.

    rgb      PIL image (640x480)        depth  float32 array (240x320), metres
    pose     dict x, y, z, roll, pitch, yaw (world frame, from ground truth)
    goal_xy  (x, y) goal in the world frame
    vamos_fn function(image, goal_pixel, instruction) -> list of pixel paths, or None
    height_map, known   21x21 height map around the robot + known mask (affordance grid,
             see affordance/terrain.py), sent by vla_navigator
    scorer   affordance.scorer.Scorer: turns the height map into a cost map. If given (and a
             height map was sent), paths are judged by their worst cell on the cost map
             instead of by the depth-image clearance check.
    explore  True right after a 'blocked' turn: don't answer 'turn' (face the goal) but look
             for a path in the current view, so the robot can detour around an obstacle that
             sits between it and the goal (otherwise it turns back and forth forever).

    Returns a dict:
      status     'arrived' | 'turn' | 'ok' | 'blocked'
      turn       rad to turn in place (for 'turn' and 'blocked')
      waypoints  [[x, y], ...] in the world frame (for 'ok')
      source     'direct' | 'vamos' | 'arc'
      debug      PIL image showing what happened
    """
    W, H = rgb.size
    roll, pitch, yaw = pose['roll'], pose['pitch'], pose['yaw']
    c, s = math.cos(yaw), math.sin(yaw)
    to_level = np.array([[c, s], [-s, c]])          # world xy offset -> level xy
    goal_level = to_level @ (np.array(goal_xy) - [pose['x'], pose['y']])
    dist = float(np.linalg.norm(goal_level))
    bearing = math.atan2(goal_level[1], goal_level[0])
    result = {'status': 'ok', 'turn': 0.0, 'waypoints': [], 'source': '',
              'goal_dist': dist, 'candidates': []}

    # Candidate paths: (source, level-frame xy points starting at the robot[, pixel path]).
    # Created here, before any early return, because finish() draws them.
    candidates = []
    points = depth_to_level_points(depth, roll, pitch)
    mask, obstacles = find_obstacles(points)

    # How paths are judged: cost map (affordance model or rules) if we have one, else the
    # depth-image clearance check. The level frame is the affordance grid's frame.
    costmap = None
    if scorer is not None and height_map is not None:
        known = np.ones_like(height_map) if known is None else known
        costmap = scorer(np.asarray(height_map, np.float32), np.asarray(known, np.float32))
        result['scorer'] = scorer.name

    def judge(path):
        """(safe?, info) for a level-frame path."""
        if costmap is not None:
            c = path_cost(costmap, path)
            return c < scorer.threshold, {'cost': round(c, 3)}
        cl = clearance(path, obstacles)
        return cl > HALF_WIDTH, {'clearance': round(cl, 2)}

    def badness(path, info):
        """Lower is better: how far the path ends from the subgoal, plus its risk."""
        end = float(np.linalg.norm(path[-1] - sub))
        if 'cost' in info:   # 3 m of detour is worth as much as reaching the threshold
            return end + 3.0 * info['cost'] / scorer.threshold
        return end - 0.3 * min(info['clearance'], 3.0)

    def finish(status, chosen=None, note=''):
        result['status'] = status
        if chosen is not None:
            world = np.array([pose['x'], pose['y']]) + chosen @ to_level   # to_level.T = level->world
            result['waypoints'] = world.round(3).tolist()
        px_list = [c[2] if len(c) > 2 else None for c in candidates]
        result['debug'] = draw_debug(rgb, mask, result, px_list, chosen, goal_px, obstacles,
                                     sub, roll, pitch, note or status, costmap, known,
                                     scorer.threshold if costmap is not None else None)
        return result

    sub = goal_level if dist <= SUBGOAL_DIST else goal_level / dist * SUBGOAL_DIST
    if explore and abs(bearing) > MAX_BEARING:
        # Exploring (the last plan was blocked and the robot turned away): aim at the edge of
        # the view on the goal's side instead of turning back to face the obstacle again.
        b = math.copysign(MAX_BEARING, bearing)
        sub = min(dist, SUBGOAL_DIST) * np.array([math.cos(b), math.sin(b)])
    sub3 = np.array([[sub[0], sub[1], -BASE_HEIGHT]])
    goal_px, _ = level_to_pixel(sub3, roll, pitch, W, H)
    goal_px = goal_px[0]

    if dist < 1.0:
        return finish('arrived', note='arrived at goal')
    if abs(bearing) > MAX_BEARING and not explore:
        result['turn'] = bearing
        return finish('turn', note=f'goal is {math.degrees(bearing):.0f} deg off: turning')

    # Candidate paths: (source, level-frame xy points starting at the robot[, pixel path])
    if dist <= DIRECT_DIST:
        candidates.append(('direct', np.array([[0, 0], sub])))
    elif vamos_fn is not None:
        gp = (float(np.clip(goal_px[0], 5, W - 5)), float(np.clip(goal_px[1], 5, H - 5)))
        for path_px in vamos_fn(rgb, gp, instruction):
            pts = pixel_path_to_level(path_px, points, (W, H))
            if len(pts) >= 2:
                candidates.append(('vamos', np.array([[0.0, 0.0]] + pts), path_px))

    for cand in candidates:
        ok, info = judge(cand[1])
        result['candidates'].append({'source': cand[0], 'safe': bool(ok), **info})
    safe = [(c, r) for c, r in zip(candidates, result['candidates']) if r['safe']]
    if safe:
        # Prefer the path that ends closest to the (sub)goal and is least risky
        best = min(safe, key=lambda cr: badness(cr[0][1], cr[1]))
        result['source'] = best[0][0]
        return finish('ok', best[0][1], f'{best[0][0]}: {len(safe)}/{len(candidates)} paths safe')

    # Fallback: constant-curvature arcs that stay inside the camera's view
    best, best_score = None, np.inf
    for k in np.linspace(-0.8, 0.8, 17):
        path = arc(k)
        end_px, vis = level_to_pixel(np.c_[path[-1:], [-BASE_HEIGHT]], roll, pitch, W, H)
        ok, info = judge(path)
        if not vis[0] or not ok:
            continue
        score = badness(path, info)
        if score < best_score:
            best, best_score = path, score
    if best is not None:
        result['source'] = 'arc'
        return finish('ok', best, f'all {len(candidates)} planner paths blocked: using an arc')

    # Nothing drivable in view: turn away from the worse side
    if costmap is not None:
        left, right = costmap[:MID].mean(), costmap[MID + 1:].mean()   # row 0 = left
    else:
        left = np.sum(obstacles[:, 1] > 0) if len(obstacles) else 0
        right = len(obstacles) - left
    result['turn'] = -0.6 if left > right else 0.6
    return finish('blocked', note='no safe path in view: turning to look elsewhere')


def draw_debug(rgb, mask, result, px_list, chosen, goal_px, obstacles, sub, roll, pitch, note,
               costmap=None, known=None, threshold=None):
    """Camera view (obstacles tinted red, candidate paths, chosen path) + top-down view."""
    W, H = rgb.size
    img = rgb.copy()
    red = Image.new('RGB', img.size, (255, 0, 0))
    m = Image.fromarray((mask * 110).astype(np.uint8)).resize(img.size, Image.NEAREST)
    img = Image.composite(red, img, m)
    d = ImageDraw.Draw(img)
    # Candidate VAMOS paths as the model drew them: green = safe, red = blocked
    for info, px in zip(result['candidates'], px_list):
        if px is not None:
            d.line([tuple(p) for p in px], fill=(0, 255, 0) if info['safe'] else (255, 60, 60),
                   width=2)
    # Chosen path (yellow), drawn on the ground plane
    if chosen is not None:
        dense = densify(chosen, 0.3)
        uv, vis = level_to_pixel(np.c_[dense, np.full(len(dense), -BASE_HEIGHT)],
                                 roll, pitch, W, H)
        line = [tuple(p) for p, v in zip(uv, vis) if v]
        if len(line) > 1:
            d.line(line, fill=(255, 220, 0), width=5)
    gx, gy = float(np.clip(goal_px[0], 0, W)), float(np.clip(goal_px[1], 0, H))
    d.ellipse([gx - 9, gy - 9, gx + 9, gy + 9], outline=(255, 0, 255), width=4)
    d.rectangle([0, 0, W, 22], fill=(0, 0, 0))
    d.text((6, 5), f"{note}   (goal {result['goal_dist']:.1f} m)", fill=(255, 255, 255))

    # Top-down view: robot (blue box) at the bottom centre, x forward = up, 22 px per metre
    top = Image.new('RGB', (250, H), (30, 30, 30))
    t = ImageDraw.Draw(top)
    scale, ox, oy = 22.0, 125, H - 40

    def tp(xy):
        return ox - xy[1] * scale, oy - xy[0] * scale
    if costmap is not None:
        # Cost map cells: green = fine, yellow = near the threshold, red = above it
        for row in range(GRID):
            for col in range(GRID):
                if known is not None and known[row][col] < 0.5:
                    continue
                c = min(costmap[row][col] / threshold, 2.0) / 2.0
                x0, y0 = tp((col * RES - RES / 2, (MID - row) * RES + RES / 2))
                t.rectangle([x0, y0, x0 + RES * scale - 1, y0 + RES * scale - 1],
                            fill=(int(40 + 200 * c), int(140 * (1 - c) + 40), 40))
    for r in range(2, 12, 2):
        t.ellipse([ox - r * scale, oy - r * scale, ox + r * scale, oy + r * scale], outline=(60, 60, 60))
    for x, y in obstacles[::3]:
        px, py = tp((x, y))
        t.point((px, py), fill=(255, 70, 70))
    if chosen is not None:
        t.line([tp(p) for p in densify(chosen, 0.3)], fill=(255, 220, 0), width=3)
    sx, sy = tp(sub)
    t.ellipse([sx - 5, sy - 5, sx + 5, sy + 5], outline=(255, 0, 255), width=2)
    t.rectangle([ox - HALF_WIDTH * scale, oy - 0.86 * scale, ox + HALF_WIDTH * scale,
                 oy + 1.1 * scale], outline=(120, 160, 255), width=2)
    t.text((6, 5), 'top-down (2 m rings)' + (f", {result.get('scorer')} cost map"
                                             if costmap is not None else ''), fill=(200, 200, 200))

    out = Image.new('RGB', (W + top.width, H))
    out.paste(img, (0, 0))
    out.paste(top, (W, 0))
    return out
