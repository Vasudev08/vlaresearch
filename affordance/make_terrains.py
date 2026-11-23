#!/usr/bin/env python3
"""Generate random training terrains + Gazebo worlds for affordance data collection.

Each terrain is a 64 x 64 m square split into 8 x 8 m tiles. Every tile gets one random
feature on top of gentle rolling ground:

  mesa   elliptical bump with a flat top and sides at angle a. Gentle a = slope,
         steep a = step / ledge, elongated = ridge. This one shape covers most cases.
  pit    the same shape pushed down: hole, ditch, trench
  hill   a big, tall mesa: long climbs and side slopes
  rocks  several small, steep, rounded bumps
  wall   tall, thin, near-vertical ridge (clearly impossible)
  rough  high-frequency bumps
  flat   nothing extra (clearly easy)

Parameter ranges deliberately straddle the robot's limits (0.3 m wheels, ~0.22 m ground
clearance), so the data has easy, impossible and, most usefully, borderline cases.

Output per terrain, in affordance/data/terrains/<name>/:
  heightmap.png  16-bit, 513 x 513 (0.125 m per pixel)
  terrain.npz    sizes and parameters (read by terrain.Terrain.from_meta)
  world.sdf      the terrain + N sensor-free copies of vehicle_blue (r0, r1, ...)

Usage:
  python3 affordance/make_terrains.py                   # train_0..train_5 + test_0
  python3 affordance/make_terrains.py --robots 4 --names a b --seeds 1 2
"""
import argparse
import copy
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DEFAULT_OUT = HERE / 'data' / 'terrains'
ROBOT_SOURCE = ROOT / 'src' / 'ugv_sim' / 'worlds' / 'ugv_world.sdf'

PIXELS = 513          # 2^9 + 1 (Gazebo needs 2^n + 1)
SIZE = 64.0           # metres per side
TILE = 8.0            # metres per tile
FEATURES = {'mesa': 0.30, 'pit': 0.14, 'hill': 0.12, 'rocks': 0.16,
            'wall': 0.08, 'rough': 0.10, 'flat': 0.10}


def smooth_noise(n, cells, rng):
    grid = rng.random((cells + 1, cells + 1)).astype(np.float32)
    return np.asarray(Image.fromarray(grid, mode='F').resize((n, n), Image.BICUBIC))


def mesa(xx, yy, cx, cy, radius, aspect, theta, height, angle_deg):
    """Flat-topped bump whose sides rise at exactly angle_deg until reaching `height`.

    The flat top is a capsule (a rectangle with round ends): half-length `radius` (m) and
    half-width radius / aspect, rotated by theta. aspect 1 = round top.
    """
    c, s = math.cos(theta), math.sin(theta)
    u = (xx - cx) * c + (yy - cy) * s
    v = -(xx - cx) * s + (yy - cy) * c
    half_w = radius / aspect
    # distance (m) from the capsule's edge, <= 0 inside it
    d = np.hypot(np.maximum(abs(u) - (radius - half_w), 0), v) - half_w
    run = abs(height) / math.tan(math.radians(angle_deg))  # horizontal length of the side
    return height * np.clip(1 - d / max(run, 1e-3), 0, 1)


def tile_feature(kind, xx, yy, cx, cy, rng):
    """Height field (m) for one tile centred at (cx, cy). Also returns its parameters."""
    j = lambda: rng.uniform(-1.5, 1.5)            # jitter the centre inside the tile
    if kind == 'mesa':
        p = dict(radius=rng.uniform(0.5, 3.0), aspect=rng.choice([1, 1, 2, 4]),
                 theta=rng.uniform(0, math.pi), height=rng.uniform(0.05, 1.0),
                 angle_deg=rng.uniform(8, 85))
        return mesa(xx, yy, cx + j(), cy + j(), **p), p
    if kind == 'pit':
        p = dict(radius=rng.uniform(0.3, 2.5), aspect=rng.choice([1, 2, 6]),
                 theta=rng.uniform(0, math.pi), height=-rng.uniform(0.05, 0.9),
                 angle_deg=rng.uniform(10, 85))
        return mesa(xx, yy, cx + j(), cy + j(), **p), p
    if kind == 'hill':
        p = dict(radius=rng.uniform(0.5, 2.0), aspect=1.0, theta=0.0,
                 height=rng.uniform(1.0, 2.5), angle_deg=rng.uniform(10, 40))
        return mesa(xx, yy, cx + j(), cy + j(), **p), p
    if kind == 'rocks':
        z = np.zeros_like(xx)
        k = int(rng.integers(3, 12))
        for _ in range(k):
            bx, by = cx + rng.uniform(-3.5, 3.5), cy + rng.uniform(-3.5, 3.5)
            r, h = rng.uniform(0.15, 0.6), rng.uniform(0.08, 0.6)
            z = np.maximum(z, h * np.exp(-((xx - bx) ** 2 + (yy - by) ** 2) / (2 * (r / 2) ** 2)))
        return z, dict(count=k)
    if kind == 'wall':
        p = dict(radius=rng.uniform(1.5, 3.5), aspect=rng.uniform(8, 20),
                 theta=rng.uniform(0, math.pi), height=rng.uniform(0.6, 1.2), angle_deg=85.0)
        return mesa(xx, yy, cx + j(), cy + j(), **p), p
    if kind == 'rough':
        amp = rng.uniform(0.05, 0.35)
        # local high-frequency noise, faded out towards the tile edges
        n = xx.shape[0]
        noise = smooth_noise(n, int(SIZE / 0.6), rng) - 0.5
        window = np.clip(1 - np.maximum(abs(xx - cx), abs(yy - cy)) / (TILE / 2), 0, 1) ** 0.5
        return 2 * amp * noise * np.clip(window * 3, 0, 1), dict(amp=amp)
    return np.zeros_like(xx), {}


def build_heights(rng):
    coords = (np.arange(PIXELS) / (PIXELS - 1) - 0.5) * SIZE
    xx, yy = np.meshgrid(coords, coords[::-1])        # row 0 = +y edge (Gazebo)
    z = 0.35 * smooth_noise(PIXELS, 8, rng) + 0.1 * smooth_noise(PIXELS, 32, rng)
    kinds, probs = list(FEATURES), np.array(list(FEATURES.values()))
    tiles = []
    n_tiles = int(SIZE / TILE)
    for ti in range(n_tiles):
        for tj in range(n_tiles):
            cx = -SIZE / 2 + (tj + 0.5) * TILE
            cy = -SIZE / 2 + (ti + 0.5) * TILE
            kind = str(rng.choice(kinds, p=probs / probs.sum()))
            dz, params = tile_feature(kind, xx, yy, cx, cy, rng)
            z += dz
            tiles.append(dict(kind=kind, cx=cx, cy=cy, **params))
    # Keep a 2 m flat-ish border so robots never fall off the edge of the heightmap
    edge = np.minimum(SIZE / 2 - abs(xx), SIZE / 2 - abs(yy))
    border = np.clip(edge / 2.0, 0, 1)
    z = z * border + np.median(z) * (1 - border)
    return z.astype(np.float32), tiles


def robot_model(source=ROBOT_SOURCE):
    """vehicle_blue from the main world, without sensors (no rendering needed)."""
    root = ET.parse(source).getroot()
    model = root.find(".//model[@name='vehicle_blue']")
    for link in model.findall('link'):
        for sensor in link.findall('sensor'):
            link.remove(sensor)
        for vis in list(link.findall('visual')):
            if vis.get('name') != 'visual':        # lidar/camera housings
                link.remove(vis)
    for plugin in model.findall('plugin'):
        if 'OdometryPublisher' in plugin.get('name', ''):
            model.remove(plugin)
    return model


def write_world(path, name, robots, starts):
    template = robot_model()
    sdf = ET.Element('sdf', version='1.6')
    world = ET.SubElement(sdf, 'world', name=name)
    physics = ET.SubElement(world, 'physics', name='1ms', type='ignored')
    ET.SubElement(physics, 'max_step_size').text = '0.001'   # same as ugv_world.sdf
    ET.SubElement(physics, 'real_time_factor').text = '0'    # 0 = as fast as possible
    for f, n in [('gz-sim-physics-system', 'Physics'),
                 ('gz-sim-user-commands-system', 'UserCommands')]:   # set_pose service
        ET.SubElement(world, 'plugin', filename=f, name=f'gz::sim::systems::{n}')
    ET.SubElement(world, 'gravity').text = '0 0 -9.8'

    terrain = ET.SubElement(world, 'model', name='terrain')
    ET.SubElement(terrain, 'static').text = 'true'
    link = ET.SubElement(terrain, 'link', name='link')
    col = ET.SubElement(link, 'collision', name='collision')
    hm = ET.SubElement(ET.SubElement(col, 'geometry'), 'heightmap')
    ET.SubElement(hm, 'uri').text = 'heightmap.png'
    ET.SubElement(hm, 'size').text = f'{SIZE} {SIZE} {robots["size_z"]}'
    fr = ET.SubElement(ET.SubElement(ET.SubElement(col, 'surface'), 'friction'), 'ode')
    ET.SubElement(fr, 'mu').text = '1'
    ET.SubElement(fr, 'mu2').text = '1'

    for i, (x, y, z) in enumerate(starts):
        m = copy.deepcopy(template)
        m.set('name', f'r{i}')
        m.find('pose').text = f'{x:.3f} {y:.3f} {z:.3f} 0 0 0'
        odom = ET.SubElement(m, 'plugin', filename='gz-sim-odometry-publisher-system',
                             name='gz::sim::systems::OdometryPublisher')
        for k, v in [('dimensions', '3'), ('odom_publish_frequency', '20'),
                     ('odom_topic', f'/model/r{i}/gt_odom'), ('tf_topic', f'/model/r{i}/gt_tf')]:
            ET.SubElement(odom, k).text = v
        world.append(m)
    ET.indent(sdf)
    path.write_text('<?xml version="1.0" ?>\n' + ET.tostring(sdf, encoding='unicode'))


def region_centres(n_robots):
    """Split the terrain into a k x k grid of regions, one robot per region."""
    k = math.ceil(math.sqrt(n_robots))
    w = SIZE / k
    cs = [(-SIZE / 2 + (j + 0.5) * w, -SIZE / 2 + (i + 0.5) * w) for i in range(k) for j in range(k)]
    return cs[:n_robots], w


def make(name, seed, n_robots, out_root):
    rng = np.random.default_rng(seed)
    z, tiles = build_heights(rng)
    z -= z.min()
    size_z = max(float(z.max()), 0.1)
    out = out_root / name
    out.mkdir(parents=True, exist_ok=True)
    Image.fromarray((z / size_z * 65535).round().astype(np.uint16)).save(out / 'heightmap.png')

    import sys
    sys.path.insert(0, str(HERE))
    from terrain import Terrain
    terr = Terrain(out / 'heightmap.png', SIZE, size_z)
    centres, region = region_centres(n_robots)
    starts = [(x, y, float(terr.height(x, y)) + 0.6) for x, y in centres]
    write_world(out / 'world.sdf', name, {'size_z': size_z}, starts)
    np.savez(out / 'terrain.npz', png='heightmap.png', size_xy=SIZE, size_z=size_z,
             seed=seed, n_robots=n_robots, region=region, centres=np.array(centres),
             tiles=np.array([str(t) for t in tiles]))
    counts = {k: sum(t['kind'] == k for t in tiles) for k in FEATURES}
    print(f'{name}: seed {seed}, height range {size_z:.2f} m, {n_robots} robots, tiles {counts}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--names', nargs='+', default=[f'train_{i}' for i in range(6)] + ['test_0'])
    ap.add_argument('--seeds', nargs='+', type=int, default=None)
    ap.add_argument('--robots', type=int, default=4)
    ap.add_argument('--out', type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    seeds = args.seeds or [100 + i for i in range(len(args.names))]
    for name, seed in zip(args.names, seeds):
        make(name, seed, args.robots, args.out)


if __name__ == '__main__':
    main()
