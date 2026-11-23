#!/usr/bin/env python3
"""Generate the off-road course: a dirt track through obstacle stations, for demo videos.

    python3 src/ugv_sim/tools/make_offroad_world.py    # writes src/ugv_sim/worlds/offroad_*

The course (60 x 60 m) follows a driving line from the south-west to the north-east. Every
obstacle reaches into the course from ONE side, so there is always a gap of >= ~3 m: the
robot has to weave, but can always get through. Stations along the way:

  12%  boulder field            rocks scattered on both sides
  25%  log slalom               fallen logs from alternating sides
  38%  stairs                   concrete stairs up to a platform, beside the line (the cost
                                map marks 20 cm steps as not drivable: the robot goes around)
  50%  narrow gap               two big rocks, ~3.2 m apart
  62%  gully                    a 1 m deep ditch across the course, one filled crossing
  74%  camp                     barrels and crates
  87%  rock mound + cone gate   steep mound beside the line, cones marking the finish

Everything is 2.5D-friendly: obstacles stand on the ground, nothing to drive under (a
height map would see arches or overhangs as walls). Helpers are shared with the trail world
(make_demo_world.py). The robot is copied from ugv_world.sdf, with a chase camera added.
"""
import copy
import math
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image, ImageFilter

from make_demo_world import (WORLDS, at, camera_sensor, catmull_rom, normal_map, smooth_noise,
                             smoothstep, static_model, sub, trail_fields)

SIZE, PX, TEX, SEED = 60.0, 513, 2048, 11
LINE = [(-27, -22), (-21, -21), (-14, -19), (-8, -14), (-4, -8), (-3, -2), (0, 3), (5, 6),
        (9, 10), (11, 15), (16, 19), (21, 21), (26, 23)]
START, GOAL = (-21.0, -21.0), (21.0, 21.0)
GULLY_S = 0.62


def build_heights(rng, curve):
    c = (np.arange(PX) / (PX - 1) - 0.5) * SIZE
    xx, yy = np.meshgrid(c, c[::-1])
    d, sd, s = trail_fields(xx, yy, curve)
    z = 1.3 * smooth_noise(PX, 6, rng) + 0.35 * smooth_noise(PX, 18, rng) \
        + 0.06 * smooth_noise(PX, 90, rng) + 1.2 * smoothstep(6, 24, d)
    # grade the course: follow a smoothed height along the line within 3 m
    step = SIZE / (PX - 1)
    rows = np.clip(np.round((SIZE / 2 - curve[:, 1]) / step).astype(int), 0, PX - 1)
    cols = np.clip(np.round((curve[:, 0] + SIZE / 2) / step).astype(int), 0, PX - 1)
    along = np.convolve(np.pad(z[rows, cols], 50, mode='edge'), np.ones(101) / 101, mode='valid')
    graded = along[np.clip((s * (len(curve) - 1)).astype(int), 0, len(along) - 1)]
    w = 1 - smoothstep(3.0, 6.0, d)
    z = w * graded + (1 - w) * z
    # gully across the course: 1 m deep, steep banks, filled 3.5 m wide where the line crosses
    p, t, _ = at(curve, GULLY_S)
    gdir = np.array([-t[1], t[0]])
    rx, ry = xx - p[0], yy - p[1]
    along_g = rx * gdir[0] + ry * gdir[1]
    dg = np.abs(-rx * gdir[1] + ry * gdir[0])
    wobble = 0.6 * (smooth_noise(PX, 10, rng) - 0.5)
    gully = 1.0 * (1 - smoothstep(0.9, 1.5, dg + wobble))
    fill = smoothstep(1.75, 2.6, np.abs(along_g))          # 0 on the crossing, 1 elsewhere
    z -= gully * fill
    # flat start
    ds = np.hypot(xx - START[0], yy - START[1])
    z0 = float(graded[np.unravel_index(ds.argmin(), ds.shape)])
    z = z * smoothstep(3, 6, ds) + z0 * (1 - smoothstep(3, 6, ds))
    z -= z.min() - 0.05
    return z.astype(np.float32), dict(d=d, sd=sd, s=s, gully=gully * fill)


def paint(z, f, rng):
    def up(a):
        return np.asarray(Image.fromarray(a.astype(np.float32), mode='F').resize((TEX, TEX), Image.BILINEAR))
    step = SIZE / (PX - 1)
    gy, gx = np.gradient(z, step)
    slope = up(np.degrees(np.arctan(np.hypot(gx, gy))))
    d, gully = up(f['d']), up(f['gully'])
    n1, n2 = smooth_noise(TEX, 50, rng), smooth_noise(TEX, 280, rng)
    n3 = rng.random((TEX, TEX)).astype(np.float32)
    dry = np.array([128, 118, 70]) * (0.8 + 0.3 * n1[..., None]) + np.array([-25, 10, -10]) * n2[..., None]
    loose = np.array([150, 120, 84]) * (0.85 + 0.2 * n2[..., None]) * (0.9 + 0.15 * n3[..., None])
    track = np.array([118, 92, 64]) * (0.85 + 0.2 * n2[..., None]) * (0.92 + 0.1 * n3[..., None])
    rock = np.array([120, 116, 110]) * (0.7 + 0.4 * n2[..., None]) * (0.9 + 0.15 * n3[..., None])
    mud = np.array([72, 60, 46]) * (0.85 + 0.2 * n2[..., None])
    edge = 2.6 + 0.8 * (smooth_noise(TEX, 100, rng) - 0.5)
    w_loose = 1 - smoothstep(edge + 1.0, edge + 4.0, d)
    w_track = 1 - smoothstep(edge - 0.5, edge + 0.3, d)
    # two darker tyre ruts along the line
    ruts = np.exp(-((np.abs(d) - 0.65) ** 2) / (2 * 0.12 ** 2)) * w_track
    col = dry
    col = col * (1 - w_loose[..., None]) + loose * w_loose[..., None]
    col = col * (1 - w_track[..., None]) + track * w_track[..., None]
    col = col * (1 - 0.25 * ruts[..., None])
    w_rock = smoothstep(22, 32, slope)
    col = col * (1 - w_rock[..., None]) + rock * w_rock[..., None]
    w_mud = smoothstep(0.1, 0.4, gully)
    col = col * (1 - w_mud[..., None]) + mud * w_mud[..., None]
    return Image.fromarray(np.clip(col, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.6))


def write_world(z, f, curve, rng):
    src = ET.parse(WORLDS / 'ugv_world.sdf').getroot().find('world')
    sdf = ET.Element('sdf', version='1.9')
    world = sub(sdf, 'world', name='offroad')
    for e in src:
        if e.tag in ('physics', 'plugin', 'light', 'gravity'):
            world.append(copy.deepcopy(e))
    scene = sub(world, 'scene')
    sub(scene, 'ambient', '0.58 0.56 0.55 1')
    sub(scene, 'background', '0.70 0.78 0.88 1')
    sub(scene, 'shadows', 'true')
    sub(scene, 'sky')
    size_z = float(z.max())

    terrain = sub(world, 'model', name='terrain')
    sub(terrain, 'static', 'true')
    link = sub(terrain, 'link', name='link')
    col = sub(link, 'collision', name='collision')
    hm = sub(sub(col, 'geometry'), 'heightmap')
    sub(hm, 'uri', 'offroad_heightmap.png')
    sub(hm, 'size', f'{SIZE} {SIZE} {size_z:.3f}')
    fr = sub(sub(sub(col, 'surface'), 'friction'), 'ode')
    sub(fr, 'mu', 1)
    sub(fr, 'mu2', 1)
    vis = sub(link, 'visual', name='visual')
    hm = sub(sub(vis, 'geometry'), 'heightmap')
    sub(hm, 'uri', 'offroad_heightmap.png')
    tex = sub(hm, 'texture')
    sub(tex, 'size', SIZE)
    sub(tex, 'diffuse', 'offroad_diffuse.png')
    sub(tex, 'normal', 'offroad_normal.png')
    sub(hm, 'size', f'{SIZE} {SIZE} {size_z:.3f}')

    step = SIZE / (PX - 1)

    def grid(a, x, y):
        c, r = (x + SIZE / 2) / step, (SIZE / 2 - y) / step
        return float(a[int(np.clip(round(r), 0, PX - 1)), int(np.clip(round(c), 0, PX - 1))])

    def ground(x, y):
        return grid(z, x, y)

    placed = []   # (x, y, radius) of everything, to keep things apart

    def place(name, x, y, r, parts, yaw=0.0, dz=0.0):
        static_model(world, name, (x, y, ground(x, y) + dz, 0, 0, yaw), parts)
        placed.append((x, y, r))

    def free(x, y, r, gap=0.4):
        return all(math.hypot(x - a, y - b) > r + rb + gap for a, b, rb in placed)

    ROCK, LOG, CONCRETE = (0.44, 0.42, 0.39), (0.36, 0.24, 0.14), (0.62, 0.61, 0.58)

    def rock(name, x, y, r):
        place(name, x, y, r, [('ellipsoid', {'radii': f'{r:.2f} {r * rng.uniform(0.75, 1.15):.2f} '
                                             f'{r * rng.uniform(0.55, 0.85):.2f}'},
                                (0, 0, 0, 0, 0, 0), ROCK, True)], yaw=rng.uniform(0, 6.28))

    def beside(s, side, dist, along=0.0):
        """Point at fraction s of the line, `dist` m to the left (side=+1) or right (-1)."""
        p, t, n = at(curve, s)
        return p + n * side * dist + t * along, t, n

    # 1. Boulder field (12%): rocks on both sides, inner edges >= 1.6 m from the line
    for k in range(16):
        for _ in range(50):
            r = rng.uniform(0.35, 0.85)
            (x, y), _, _ = beside(0.12 + rng.uniform(-0.04, 0.04), rng.choice([-1, 1]),
                                  rng.uniform(1.6 + r, 6.5))
            if free(x, y, r):
                rock(f'boulder_{k}', x, y, r)
                break

    # 2. Log slalom (25%): logs from alternating sides, tip 1.4 m short of the line
    for k, (ds, side) in enumerate([(-0.025, 1), (0.0, -1), (0.025, 1)]):
        length = 3.2
        (x, y), t, n = beside(0.25 + ds, side, 1.4 + length / 2)
        yaw = math.atan2(n[1], n[0])
        place(f'log_{k}', x, y, length / 2, [('cylinder', {'radius': 0.25, 'length': length},
                                              (0, 0, 0, 0, math.pi / 2, 0), LOG, True)], yaw=yaw, dz=0.22)

    # 3. Stairs (38%): 4 steps of 0.2 m up to a 0.8 m platform, left of the line
    (x, y), t, n = beside(0.38, 1, 4.0)
    yaw = math.atan2(-n[1], -n[0])          # stairs face the line
    # Model frame: x points at the line. Footprint 3.0 m deep (front edge x = +1.5, nearest
    # the line, 2.5 m from it), 3.0 m wide. Step k (0..3) is 0.2 (k+1) m tall and reaches from
    # its front edge 1.5 - 0.35 k back to the rear; the top step is the platform.
    parts = []
    for k in range(4):
        depth = 3.0 - 0.35 * k
        parts.append(('box', {'size': f'{depth:.2f} 3.0 {0.2 * (k + 1):.2f}'},
                      (-0.175 * k, 0, 0.1 * (k + 1), 0, 0, 0), CONCRETE, True))
    place('stairs', x, y, 2.1, parts, yaw=yaw)
    # a steep mound opposite the stairs, so going around on the right is the only way
    (x, y), _, _ = beside(0.40, -1, 5.5)
    place('mound_stairs', x, y, 1.6, [('ellipsoid', {'radii': '1.8 1.5 1.1'}, (0, 0, 0, 0, 0, 0), ROCK, True)])

    # 4. Narrow gap (50%): two big rocks, ~3.2 m apart
    for k, side in enumerate((1, -1)):
        (x, y), _, _ = beside(0.50, side, 1.6 + 1.3)
        rock(f'gap_rock_{k}', x, y, 1.3)

    # 5. Gully (62%) is in the terrain; marker posts at the crossing
    for k, side in enumerate((1, -1)):
        (x, y), _, _ = beside(GULLY_S, side, 2.4, along=-2.0)
        place(f'post_{k}', x, y, 0.1, [('cylinder', {'radius': 0.07, 'length': 1.2},
                                        (0, 0, 0.6, 0, 0, 0), (0.9, 0.9, 0.9), True)])

    # 6. Camp (74%): barrels and crates on both sides
    for k in range(10):
        for _ in range(50):
            side = rng.choice([-1, 1])
            (x, y), _, _ = beside(0.74 + rng.uniform(-0.03, 0.03), side, rng.uniform(2.2, 6))
            if not free(x, y, 0.5):
                continue
            if k % 2:
                colr = [(0.65, 0.12, 0.08), (0.12, 0.3, 0.55), (0.2, 0.4, 0.2)][k % 3]
                place(f'barrel_{k}', x, y, 0.35, [('cylinder', {'radius': 0.3, 'length': 0.9},
                                                   (0, 0, 0.45, 0, 0, 0), colr, True)])
            else:
                place(f'crate_{k}', x, y, 0.5, [('box', {'size': '0.8 0.8 0.7'}, (0, 0, 0.35, 0, 0, 0),
                                                 (0.55, 0.4, 0.22), True)], yaw=rng.uniform(0, 6.28))
            break

    # 7. Steep rock mound (87%) left of the line + cone gate at the finish
    (x, y), _, _ = beside(0.86, 1, 4.2)
    place('mound', x, y, 2.4, [('ellipsoid', {'radii': '2.6 2.2 1.6'}, (0, 0, 0, 0, 0, 0), ROCK, True)])
    for k, side in enumerate((1, -1)):
        (x, y), _, _ = beside(0.93, side, 2.2)
        place(f'cone_{k}', x, y, 0.2, [('cylinder', {'radius': 0.2, 'length': 0.06}, (0, 0, 0.03, 0, 0, 0),
                                        (0.95, 0.45, 0.05), True),
                                       ('cylinder', {'radius': 0.12, 'length': 0.6}, (0, 0, 0.33, 0, 0, 0),
                                        (0.95, 0.45, 0.05), True)])

    # Sparse trees and scattered rocks away from the course
    n = 0
    while n < 40:
        x, y = rng.uniform(-28, 28, 2)
        if grid(f['d'], x, y) < 7 or not free(x, y, 1.6):
            continue
        h, r = rng.uniform(3.5, 6), rng.uniform(1.0, 1.6)
        green = (0.22 + rng.uniform(-0.04, 0.04), 0.33 + rng.uniform(-0.05, 0.05), 0.13)
        place(f'tree_{n}', x, y, r, [
            ('cylinder', {'radius': 0.17, 'length': h * 0.6}, (0, 0, h * 0.3, 0, 0, 0), (0.33, 0.22, 0.12), True),
            ('sphere', {'radius': r}, (0, 0, h * 0.6 + r * 0.6, 0, 0, 0), green, False)])
        n += 1
    for k in range(30):
        x, y = rng.uniform(-28, 28, 2)
        r = rng.uniform(0.3, 0.9)
        if grid(f['d'], x, y) > 5 and free(x, y, r):
            rock(f'stone_{k}', x, y, r)

    # Overhead camera (map view) and the robot with a chase camera
    cam = sub(world, 'model', name='overview_camera')
    sub(cam, 'static', 'true')
    sub(cam, 'pose', f'0 0 {size_z + 55:.2f} 0 {math.pi / 2:.5f} {math.pi / 2:.5f}')
    camera_sensor(sub(cam, 'link', name='link'), 'overview', 'overview_camera/image', '0 0 0 0 0 0',
                  1.0, 640, 640, 2, far=300)
    robot = copy.deepcopy(src.find(".//model[@name='vehicle_blue']"))
    i0 = int(np.argmin(np.linalg.norm(curve - START, axis=1)))
    t0 = curve[min(i0 + 20, len(curve) - 1)] - curve[i0]
    yaw0 = math.atan2(t0[1], t0[0])
    robot.find('pose').text = f'{START[0]} {START[1]} {ground(*START) + 0.4:.3f} 0 0 {yaw0:.3f}'
    camera_sensor(robot.find("link[@name='chassis']"), 'chase_camera', 'chase_camera/image',
                  '-4.5 0 2.0 0 0.33 0', 1.2, 640, 480, 10)
    world.append(robot)

    ET.indent(sdf)
    header = ('<?xml version="1.0" ?>\n<!-- GENERATED by src/ugv_sim/tools/make_offroad_world.py: '
              'edit that script, not this file. Start: scripts/run.sh world:=offroad -->\n')
    (WORLDS / 'offroad_world.sdf').write_text(header + ET.tostring(sdf, encoding='unicode'))
    return size_z, placed


def main():
    rng = np.random.default_rng(SEED)
    curve = catmull_rom(LINE)
    z, f = build_heights(rng, curve)
    Image.fromarray((z / z.max() * 65535).round().astype(np.uint16)).save(WORLDS / 'offroad_heightmap.png')
    paint(z, f, rng).save(WORLDS / 'offroad_diffuse.png')
    normal_map(rng).save(WORLDS / 'offroad_normal.png')
    size_z, placed = write_world(z, f, curve, rng)
    np.save(WORLDS / 'offroad_trail.npy', curve.astype(np.float32))
    # Route: a point every ~5 m along the line, skipping any that land near an obstacle,
    # then the goal (last entry)
    i0 = int(np.argmin(np.linalg.norm(curve - START, axis=1)))
    i1 = int(np.argmin(np.linalg.norm(curve - GOAL, axis=1)))
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(curve[i0:i1 + 1], axis=0), axis=1))]
    route = []
    for m in np.arange(5.0, arc[-1] - 3.0, 5.0):
        x, y = curve[i0 + int(np.searchsorted(arc, m))]
        if all(math.hypot(x - a, y - b) > r + 1.0 for a, b, r in placed):
            route.append((x, y))
    route.append(GOAL)
    (WORLDS / 'offroad_route.txt').write_text('; '.join(f'{x:.1f},{y:.1f}' for x, y in route) + '\n')
    print(f'wrote {WORLDS}/offroad_world.sdf: {len(placed)} objects, height range {size_z:.2f} m, '
          f'route {len(route) - 1} waypoints + goal {GOAL} over {arc[-1]:.0f} m')


if __name__ == '__main__':
    main()
