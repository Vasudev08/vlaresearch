#!/usr/bin/env python3
"""Generate the demo world: a trail through a grassy valley, for videos of the VLA robot.

    python3 src/ugv_sim/tools/make_demo_world.py     # writes src/ugv_sim/worlds/demo_*

What's in it (60 x 60 m, robot starts at the south-west end of the trail):
  - a dirt trail winding north-east through a valley between grassy hills
  - a creek crossing the trail: deep with steep banks, except a shallow ford where the
    trail crosses (the robot must cross at the ford)
  - a steep rocky ridge beside the trail, a rock garden, a fallen log half across the
    trail, trees along the way
  - ONE big texture stretched over the whole terrain (<texture><size> = terrain size), so
    the trail, grass and rock are painted exactly where they are in the terrain shape
  - a chase camera behind the robot and an overhead camera, for the demo video

The robot (vehicle_blue with all its sensors) is copied from ugv_world.sdf, so it stays
identical to the one used everywhere else.
"""
import copy
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

HERE = Path(__file__).resolve().parent
WORLDS = HERE.parent / 'worlds'
SIZE = 60.0          # metres per side
PX = 513             # heightmap pixels per side (2^9 + 1): 0.117 m per pixel
TEX = 2048           # texture pixels per side: 3 cm per pixel
SEED = 7

# Trail control points (x, y), south-west to north-east. Gentle bends, so a goal at the
# far end is never far off to the side (the navigator turns towards goals > 26 deg off).
TRAIL = [(-26, -24), (-20, -20), (-14, -18), (-9, -13), (-6, -7), (-5, -1), (-1, 4),
         (4, 6), (9, 9), (13, 14), (18, 18), (24, 23)]
START = (-20.0, -20.0)
GOAL = (18.0, 18.0)


def catmull_rom(points, step=0.1):
    """Smooth curve through the points, sampled every `step` metres (approx.)."""
    p = np.array(points, float)
    p = np.vstack([p[0] - (p[1] - p[0]), p, p[-1] + (p[-1] - p[-2])])
    out = []
    for i in range(1, len(p) - 2):
        p0, p1, p2, p3 = p[i - 1], p[i], p[i + 1], p[i + 2]
        n = max(2, int(np.linalg.norm(p2 - p1) / step))
        for t in np.linspace(0, 1, n, endpoint=False):
            t2, t3 = t * t, t * t * t
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2
                              + (-p0 + 3 * p1 - 3 * p2 + p3) * t3))
    out.append(p[-2])
    return np.array(out)


def smooth_noise(n, cells, rng):
    grid = rng.random((cells + 1, cells + 1)).astype(np.float32)
    return np.asarray(Image.fromarray(grid, mode='F').resize((n, n), Image.BICUBIC))


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def trail_fields(xx, yy, curve):
    """Distance to the trail, signed (+ = left of travel direction), and position along it (0..1)."""
    tang = np.gradient(curve, axis=0)
    tang /= np.linalg.norm(tang, axis=1, keepdims=True)
    pts = np.stack([xx.ravel(), yy.ravel()], 1)
    best_d = np.full(len(pts), np.inf)
    best_i = np.zeros(len(pts), int)
    for k in range(0, len(curve), 200):                 # chunked nearest-point search
        seg = curve[k:k + 200]
        d = np.linalg.norm(pts[:, None, :] - seg[None], axis=2)
        i = d.argmin(1)
        better = d[np.arange(len(pts)), i] < best_d
        best_d[better] = d[np.arange(len(pts)), i][better]
        best_i[better] = i[better] + k
    rel = pts - curve[best_i]
    side = np.sign(tang[best_i, 0] * rel[:, 1] - tang[best_i, 1] * rel[:, 0])
    shape = xx.shape
    return (best_d.reshape(shape), (best_d * side).reshape(shape),
            (best_i / (len(curve) - 1)).reshape(shape))


def at(curve, s):
    """Point and unit tangent / left normal of the trail at fraction s."""
    i = int(s * (len(curve) - 1))
    t = curve[min(i + 5, len(curve) - 1)] - curve[max(i - 5, 0)]
    t /= np.linalg.norm(t)
    return curve[i], t, np.array([-t[1], t[0]])


def build_heights(rng, curve):
    c = (np.arange(PX) / (PX - 1) - 0.5) * SIZE
    xx, yy = np.meshgrid(c, c[::-1])                      # row 0 = +y edge (Gazebo)
    d, sd, s = trail_fields(xx, yy, curve)

    # Rolling hills, rising away from the trail (a valley)
    base = 1.6 * smooth_noise(PX, 5, rng) + 0.5 * smooth_noise(PX, 14, rng) + 0.08 * smooth_noise(PX, 60, rng)
    z = base + 1.8 * smoothstep(5, 22, d)

    # Steep rocky ridge on the left of the trail, mid-way: a band 6-13 m from the trail
    # with ~35 deg sides, tapering in and out along the trail and wobbling a little
    ridge = smoothstep(0.38, 0.47, s) * (1 - smoothstep(0.58, 0.68, s))
    wob = 1.5 * (smooth_noise(PX, 8, rng) - 0.5)
    z += 2.2 * ridge * smoothstep(5.5, 8.5, sd + wob) * (1 - smoothstep(11, 15, sd + wob))

    # Grade the trail: inside 2.2 m it follows a smoothed along-trail height; blend out to 5 m
    idx = (s * (len(curve) - 1)).astype(int)
    step = SIZE / (PX - 1)
    rows = np.clip(np.round((SIZE / 2 - curve[:, 1]) / step).astype(int), 0, PX - 1)
    cols = np.clip(np.round((curve[:, 0] + SIZE / 2) / step).astype(int), 0, PX - 1)
    along = z[rows, cols]                                  # terrain height along the trail
    along = np.convolve(np.pad(along, 50, mode='edge'), np.ones(101) / 101, mode='valid')  # ~10 m
    graded = along[np.clip(idx, 0, len(along) - 1)]
    w = 1 - smoothstep(2.2, 5.0, d)
    z = w * graded + (1 - w) * z

    # Creek across the trail at 33%: 0.9 m deep with steep banks, except a shallow ford
    p, t, _ = at(curve, 0.33)
    cdir = np.array([math.cos(math.atan2(t[1], t[0]) + math.pi / 2 + 0.35),
                     math.sin(math.atan2(t[1], t[0]) + math.pi / 2 + 0.35)])
    rel_x, rel_y = xx - p[0], yy - p[1]
    along_c = rel_x * cdir[0] + rel_y * cdir[1]
    dc = np.abs(-rel_x * cdir[1] + rel_y * cdir[0])
    deep = 0.9 * (1 - smoothstep(1.1, 1.6, dc))
    shallow = 0.2 * (1 - smoothstep(0.6, 3.2, dc))
    ford = 1 - smoothstep(2.6, 4.0, np.abs(along_c))
    creek = ford * shallow + (1 - ford) * deep          # runs right across the map
    z -= creek

    # Flat start area
    ds = np.hypot(xx - START[0], yy - START[1])
    z = z * smoothstep(3, 6, ds) + float(graded[np.unravel_index(ds.argmin(), ds.shape)]) * (1 - smoothstep(3, 6, ds))
    z -= z.min() - 0.05
    return z.astype(np.float32), dict(d=d, sd=sd, s=s, creek=creek, creek_line=(p, cdir))


def paint(z, f, rng):
    """Colour texture from the terrain: grass, dirt trail, rock on steep ground, mud in the creek."""
    def up(a):
        return np.asarray(Image.fromarray(a.astype(np.float32), mode='F').resize((TEX, TEX), Image.BILINEAR))
    step = SIZE / (PX - 1)
    gy, gx = np.gradient(z, step)
    slope = up(np.degrees(np.arctan(np.hypot(gx, gy))))
    d, creek, height = up(f['d']), up(f['creek']), up(z)
    n1 = smooth_noise(TEX, 60, rng)
    n2 = smooth_noise(TEX, 300, rng)
    n3 = rng.random((TEX, TEX)).astype(np.float32)
    grass = np.array([78, 112, 48]) * (0.75 + 0.35 * n1[..., None]) + np.array([20, 18, -5]) * n2[..., None]
    grass = grass + (height[..., None] / height.max()) * np.array([15, 12, 0])    # drier uphill
    dirt = np.array([132, 104, 72]) * (0.85 + 0.2 * n2[..., None]) * (0.92 + 0.12 * n3[..., None])
    rock = np.array([118, 114, 108]) * (0.7 + 0.45 * n2[..., None]) * (0.9 + 0.15 * n3[..., None])
    mud = np.array([70, 58, 44]) * (0.85 + 0.2 * n2[..., None])
    # wavy trail edge, with tufts of grass
    edge = 1.7 + 0.5 * (smooth_noise(TEX, 120, rng) - 0.5)
    w_dirt = 1 - smoothstep(edge - 0.35, edge + 0.35, d)
    w_dirt *= np.where(n3 > 0.985, 0.3, 1.0)
    w_rock = smoothstep(24, 34, slope)
    w_mud = smoothstep(0.08, 0.3, creek)
    col = grass
    col = col * (1 - w_dirt[..., None]) + dirt * w_dirt[..., None]
    col = col * (1 - w_rock[..., None]) + rock * w_rock[..., None]
    col = col * (1 - w_mud[..., None]) + mud * w_mud[..., None]
    img = Image.fromarray(np.clip(col, 0, 255).astype(np.uint8))
    return img.filter(ImageFilter.GaussianBlur(0.6))


def normal_map(rng):
    n = smooth_noise(512, 128, rng) + 0.5 * smooth_noise(512, 256, rng)
    gy, gx = np.gradient(n)
    nrm = np.stack([-gx * 2, -gy * 2, np.ones_like(gx)], -1)   # subtle: strong maps look blotchy
    nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True)
    return Image.fromarray(((nrm * 0.5 + 0.5) * 255).astype(np.uint8))


# --- SDF helpers -------------------------------------------------------------------
def sub(parent, tag, text=None, **attrs):
    e = ET.SubElement(parent, tag, **attrs)
    if text is not None:
        e.text = str(text)
    return e


def material(parent, rgb):
    m = sub(parent, 'material')
    sub(m, 'ambient', f'{rgb[0]} {rgb[1]} {rgb[2]} 1')
    sub(m, 'diffuse', f'{rgb[0]} {rgb[1]} {rgb[2]} 1')
    sub(m, 'specular', '0.05 0.05 0.05 1')


def static_model(world, name, pose, parts):
    """parts: list of (geometry_tag, geometry_children dict, local pose, rgb, collide)."""
    m = sub(world, 'model', name=name)
    sub(m, 'static', 'true')
    sub(m, 'pose', ' '.join(f'{v:.3f}' for v in pose))
    link = sub(m, 'link', name='link')
    for k, (geo, kids, lp, rgb, collide) in enumerate(parts):
        for kind in (['visual', 'collision'] if collide else ['visual']):
            e = sub(link, kind, name=f'{kind}{k}')
            sub(e, 'pose', ' '.join(f'{v:.3f}' for v in lp))
            g = sub(sub(e, 'geometry'), geo)
            for tag, val in kids.items():
                sub(g, tag, val)
            if kind == 'visual':
                material(e, rgb)


def camera_sensor(parent, name, topic, pose, hfov, w, h, rate, far=200):
    s = sub(parent, 'sensor', name=name, type='camera')
    sub(s, 'pose', pose)
    sub(s, 'always_on', 'true')
    sub(s, 'update_rate', rate)
    sub(s, 'topic', topic)
    cam = sub(s, 'camera')
    sub(cam, 'horizontal_fov', hfov)
    img = sub(cam, 'image')
    sub(img, 'width', w)
    sub(img, 'height', h)
    sub(img, 'format', 'R8G8B8')
    clip = sub(cam, 'clip')
    sub(clip, 'near', 0.1)
    sub(clip, 'far', far)


def write_world(z, f, curve, rng):
    src = ET.parse(WORLDS / 'ugv_world.sdf').getroot().find('world')
    sdf = ET.Element('sdf', version='1.9')
    world = sub(sdf, 'world', name='demo')
    for e in src:                                   # physics, system plugins, the sun
        if e.tag in ('physics', 'plugin', 'light', 'gravity'):
            world.append(copy.deepcopy(e))
    scene = sub(world, 'scene')
    sub(scene, 'ambient', '0.55 0.55 0.6 1')
    sub(scene, 'background', '0.62 0.76 0.92 1')
    sub(scene, 'shadows', 'true')
    sub(scene, 'sky')
    size_z = float(z.max())

    terrain = sub(world, 'model', name='terrain')
    sub(terrain, 'static', 'true')
    link = sub(terrain, 'link', name='link')
    col = sub(link, 'collision', name='collision')
    hm = sub(sub(col, 'geometry'), 'heightmap')
    sub(hm, 'uri', 'demo_heightmap.png')
    sub(hm, 'size', f'{SIZE} {SIZE} {size_z:.3f}')
    fr = sub(sub(sub(col, 'surface'), 'friction'), 'ode')
    sub(fr, 'mu', 1)
    sub(fr, 'mu2', 1)
    vis = sub(link, 'visual', name='visual')
    hm = sub(sub(vis, 'geometry'), 'heightmap')
    sub(hm, 'uri', 'demo_heightmap.png')
    tex = sub(hm, 'texture')
    sub(tex, 'size', SIZE)                          # one texture over the whole terrain
    sub(tex, 'diffuse', 'demo_diffuse.png')
    sub(tex, 'normal', 'demo_normal.png')
    sub(hm, 'size', f'{SIZE} {SIZE} {size_z:.3f}')

    step = SIZE / (PX - 1)

    def ground(x, y):
        c, r = (x + SIZE / 2) / step, (SIZE / 2 - y) / step
        return float(z[int(np.clip(round(r), 0, PX - 1)), int(np.clip(round(c), 0, PX - 1))])

    d, sd, s = f['d'], f['sd'], f['s']

    def field(a, x, y):
        c, r = (x + SIZE / 2) / step, (SIZE / 2 - y) / step
        return float(a[int(np.clip(round(r), 0, PX - 1)), int(np.clip(round(c), 0, PX - 1))])

    placed = []

    def free(x, y, r):
        return all(math.hypot(x - a, y - b) > r + rb for a, b, rb in placed)

    # Trees: away from the trail, the creek and each other
    n = 0
    while n < 70:
        x, y = rng.uniform(-28, 28, 2)
        if field(d, x, y) < 4.5 or field(f['creek'], x, y) > 0.05 or not free(x, y, 2.0):
            continue
        if math.hypot(x - START[0], y - START[1]) < 6:
            continue
        h, r = rng.uniform(3.5, 6.5), rng.uniform(1.0, 1.8)
        g = ground(x, y)
        green = (0.16 + rng.uniform(-0.04, 0.04), 0.33 + rng.uniform(-0.06, 0.06), 0.12)
        static_model(world, f'tree_{n}', (x, y, g, 0, 0, rng.uniform(0, 6.28)), [
            ('cylinder', {'radius': 0.18, 'length': h * 0.6}, (0, 0, h * 0.3, 0, 0, 0), (0.33, 0.22, 0.12), True),
            ('sphere', {'radius': r}, (0, 0, h * 0.6 + r * 0.6, 0, 0, 0), green, False),
            ('sphere', {'radius': r * 0.75}, (0.4, 0.3, h * 0.6 + r * 1.3, 0, 0, 0), green, False)])
        placed.append((x, y, r))
        n += 1

    # Rock garden on the right of the trail at ~62%, plus scattered boulders
    p, t, nrm = at(curve, 0.62)
    k = 0
    for _ in range(400):
        if k >= 14:
            break
        off = -nrm * rng.uniform(2.6, 8) + t * rng.uniform(-5, 5)
        x, y = p + off
        r = rng.uniform(0.25, 0.7)
        if field(d, x, y) < 2.4 + r or not free(x, y, r):
            continue
        static_model(world, f'rock_{k}', (x, y, ground(x, y), 0, 0, rng.uniform(0, 6.28)), [
            ('ellipsoid', {'radii': f'{r:.2f} {r * rng.uniform(0.7, 1.2):.2f} {r * rng.uniform(0.5, 0.8):.2f}'},
             (0, 0, 0, 0, 0, 0), (0.45, 0.43, 0.40), True)])
        placed.append((x, y, r))
        k += 1
    for j in range(25):
        x, y = rng.uniform(-27, 27, 2)
        r = rng.uniform(0.3, 0.9)
        if field(d, x, y) < 3.5 or not free(x, y, r):
            continue
        static_model(world, f'boulder_{j}', (x, y, ground(x, y), 0, 0, rng.uniform(0, 6.28)), [
            ('ellipsoid', {'radii': f'{r:.2f} {r * 0.8:.2f} {r * 0.6:.2f}'}, (0, 0, 0, 0, 0, 0),
             (0.42, 0.40, 0.37), True)])
        placed.append((x, y, r))

    # Fallen log across the LEFT part of the trail at 78% (the right side stays open)
    p, t, nrm = at(curve, 0.78)
    c = p + nrm * 1.3
    yaw = math.atan2(nrm[1], nrm[0])
    static_model(world, 'fallen_log', (c[0], c[1], ground(*c) + 0.22, 0, math.pi / 2, yaw), [
        ('cylinder', {'radius': 0.24, 'length': 2.4}, (0, 0, 0, 0, 0, 0), (0.36, 0.24, 0.14), True)])

    # Overhead camera for the video's map view (looks straight down, image up = north)
    cam = sub(world, 'model', name='overview_camera')
    sub(cam, 'static', 'true')
    sub(cam, 'pose', f'0 0 {size_z + 55:.2f} 0 {math.pi / 2:.5f} {math.pi / 2:.5f}')
    camera_sensor(sub(cam, 'link', name='link'), 'overview', 'overview_camera/image', '0 0 0 0 0 0',
                  1.0, 640, 640, 2, far=300)

    # The robot, copied from ugv_world.sdf, plus a chase camera on its chassis
    robot = copy.deepcopy(src.find(".//model[@name='vehicle_blue']"))
    p0, t0, _ = at(curve, 0.0)
    i0 = int(np.argmin(np.linalg.norm(curve - START, axis=1)))
    t0 = curve[min(i0 + 20, len(curve) - 1)] - curve[i0]
    yaw0 = math.atan2(t0[1], t0[0])
    robot.find('pose').text = f'{START[0]} {START[1]} {ground(*START) + 0.4:.3f} 0 0 {yaw0:.3f}'
    chassis = robot.find("link[@name='chassis']")
    camera_sensor(chassis, 'chase_camera', 'chase_camera/image', '-4.5 0 2.0 0 0.33 0',
                  1.2, 640, 480, 10)
    world.append(robot)

    ET.indent(sdf)
    header = ('<?xml version="1.0" ?>\n<!-- GENERATED by src/ugv_sim/tools/make_demo_world.py: '
              'edit that script, not this file. Start: scripts/run.sh world:=demo -->\n')
    (WORLDS / 'demo_world.sdf').write_text(header + ET.tostring(sdf, encoding='unicode'))
    return size_z, yaw0


def main():
    rng = np.random.default_rng(SEED)
    curve = catmull_rom(TRAIL)
    z, f = build_heights(rng, curve)
    Image.fromarray((z / z.max() * 65535).round().astype(np.uint16)).save(WORLDS / 'demo_heightmap.png')
    paint(z, f, rng).save(WORLDS / 'demo_diffuse.png')
    normal_map(rng).save(WORLDS / 'demo_normal.png')
    size_z, yaw0 = write_world(z, f, curve, rng)
    np.save(WORLDS / 'demo_trail.npy', curve.astype(np.float32))   # for the video's map overlay
    # Route for the navigator: points every ~6 m along the trail from START to GOAL (the
    # goal itself is passed separately), like the route a map app would give.
    i0 = int(np.argmin(np.linalg.norm(curve - START, axis=1)))
    i1 = int(np.argmin(np.linalg.norm(curve - GOAL, axis=1)))
    seg = np.linalg.norm(np.diff(curve[i0:i1 + 1], axis=0), axis=1)
    arc = np.r_[0, np.cumsum(seg)]
    marks = np.arange(6.0, arc[-1] - 3.0, 6.0)
    route = [curve[i0 + int(np.searchsorted(arc, m))] for m in marks]
    route.append(GOAL)                                   # last entry = the goal
    (WORLDS / 'demo_route.txt').write_text('; '.join(f'{x:.1f},{y:.1f}' for x, y in route) + '\n')
    print(f'route: {len(route)} waypoints along {arc[-1]:.0f} m of trail -> demo_route.txt')
    print(f'wrote {WORLDS}/demo_world.sdf (+ heightmap, textures); terrain height range '
          f'{size_z:.2f} m; robot starts at {START} facing {math.degrees(yaw0):.0f} deg; '
          f'suggested goal {GOAL}')


if __name__ == '__main__':
    main()
