#!/usr/bin/env python3
"""Add people to the demo world: moving obstacles at different speeds, and standing ones.

Writes worlds/demo_walkers_world.sdf (+ demo_walkers_route.txt, a copy of the route).

    slow walker   0.7 m/s  beside the trail, ahead of the start
    walker        1.4 m/s  beside the trail, ahead of route point 4
    jogger        2.5 m/s  beside the trail, ahead of route point 5 (running animation)
    runner        3.5 m/s  ACROSS the trail, 8 m beyond the goal: the robot stops at the goal
                           facing it and never drives there, so after "DONE" the event camera
                           sees only the runner (a still camera, one moving object)
    2 standing people      beside the trail, ahead of route points 2 and 7

Placement rules (learned the hard way, 2026-11-21):
  - Nobody walks ACROSS the trail where the robot drives: the navigator has no "wait for the
    person to pass" behaviour; a person in front at planning time made every candidate path
    unsafe and its fallback arc took the robot off the trail.
  - Each person is 4-6 m ahead of a point where the robot stops to plan, and at most ~25 deg
    to the side: the event camera sees only +-30 deg, and while the robot drives its own
    motion floods the event view, so the stops are when a moving person stands out.

They are Gazebo *actors*: animated meshes that follow a scripted trajectory. They ignore
physics and gravity, so each waypoint gets the terrain height under it + HIP (the person
model's origin is at the hips, ~1 m above the feet). The robot cannot bump into them, but
every camera, the depth camera and the lidar see them. The person model is downloaded from
Gazebo Fuel the first time the world loads (needs internet once; cached in ~/.gz/fuel).

Usage:
    python3 src/ugv_sim/tools/add_walkers.py                     # demo -> demo_walkers_world.sdf
    python3 src/ugv_sim/tools/add_event_camera.py demo_walkers   # + event camera
    colcon build --symlink-install --packages-select ugv_sim
    EVENT=1 scripts/run.sh world:=demo_walkers
    WORLD=demo_walkers scripts/demo_navigate.sh
"""
import math
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2

WORLDS = Path(__file__).resolve().parent.parent / 'worlds'
FUEL = 'https://fuel.gazebosim.org/1.0/Mingfei/models/actor/tip/files/meshes/'
HIP = 1.0             # the person model's origin is at the hips, this high above the feet (m)

# Route segment i = route point i -> i+1 (route point 0 is the first waypoint; the robot
# starts before it). ahead: shift along the segment (m); side: offset from the trail
# centre (m, + = left of the driving direction).
#   name, speed (m/s), animation, segment, ahead, side
ALONGSIDE = [
    ('walker_slow', 0.7, 'walk', 0, 6.0, -2.5),
    ('walker', 1.4, 'walk', 3, 4.0, 2.5),
    ('jogger', 2.5, 'run', 4, 4.0, 2.5),
]
#   name, segment, ahead, side   (standing on the spot, facing the trail)
STANDING = [
    ('person_standing_1', 1, 6.0, -2.5),
    ('person_standing_2', 6, 6.0, -2.5),
]
#   name, speed, animation, distance beyond the goal (m), half-width of the crossing (m)
CROSSING = ('runner', 3.5, 'run', 8.0, 5.0)


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else 'demo'
    tree = ET.parse(WORLDS / f'{name}_world.sdf')
    world = tree.getroot().find('world')

    # Terrain height: heightmap PNG (0..65535) scaled to the heightmap's <size> z,
    # centred on the origin (the terrain model has no pose offset)
    hm = world.find(".//model[@name='terrain']//collision//heightmap")
    sx, sy, sz = map(float, hm.find('size').text.split())
    img = cv2.imread(str(WORLDS / hm.find('uri').text), cv2.IMREAD_UNCHANGED).astype(float)
    n = img.shape[0]

    def ground(x, y):
        c = round((x + sx / 2) / sx * (n - 1))
        r = round((sy / 2 - y) / sy * (n - 1))
        return img[min(max(r, 0), n - 1), min(max(c, 0), n - 1)] / 65535.0 * sz

    route = [tuple(map(float, p.split(','))) for p in
             (WORLDS / f'{name}_route.txt').read_text().strip().split(';')]

    def frame(i):
        """Start of route segment i, its unit direction, the unit vector to its left, length."""
        (x0, y0), (x1, y1) = route[i], route[i + 1]
        d = math.hypot(x1 - x0, y1 - y0)
        tx, ty = (x1 - x0) / d, (y1 - y0) / d
        return (x0, y0), (tx, ty), (-ty, tx), d

    def dist_to_route(x, y):
        best = 1e9
        for (x0, y0), (x1, y1) in zip(route, route[1:]):
            dx, dy = x1 - x0, y1 - y0
            u = max(0.0, min(1.0, ((x - x0) * dx + (y - y0) * dy) / (dx * dx + dy * dy)))
            best = min(best, math.hypot(x - x0 - u * dx, y - y0 - u * dy))
        return best

    def actor(aname, anim):
        a = ET.SubElement(world, 'actor', name=aname)
        skin = ET.SubElement(a, 'skin')
        ET.SubElement(skin, 'filename').text = FUEL + f'{anim}.dae'
        ET.SubElement(skin, 'scale').text = '1.0'
        an = ET.SubElement(a, 'animation', name=anim)
        ET.SubElement(an, 'filename').text = FUEL + f'{anim}.dae'
        # play the leg animation in step with the distance covered (no sliding feet)
        ET.SubElement(an, 'interpolate_x').text = 'true'
        script = ET.SubElement(a, 'script')
        ET.SubElement(script, 'loop').text = 'true'
        ET.SubElement(script, 'auto_start').text = 'true'
        return ET.SubElement(script, 'trajectory', id='0', type=anim)

    def waypoint(traj, t, x, y, yaw):
        wp = ET.SubElement(traj, 'waypoint')
        ET.SubElement(wp, 'time').text = f'{t:.3f}'
        ET.SubElement(wp, 'pose').text = f'{x:.3f} {y:.3f} {ground(x, y) + HIP:.3f} 0 0 {yaw:.4f}'

    def back_and_forth(aname, speed, anim, a, b):
        """a -> b, turn around, b -> a, turn around, forever; points follow the terrain."""
        traj = actor(aname, anim)
        length = math.hypot(b[0] - a[0], b[1] - a[1])
        steps = max(2, int(length / 0.75))
        t = 0.0
        for p, q in ((a, b), (b, a)):
            yaw = math.atan2(q[1] - p[1], q[0] - p[0])
            for k in range(steps + 1):
                waypoint(traj, t, p[0] + (q[0] - p[0]) * k / steps, p[1] + (q[1] - p[1]) * k / steps, yaw)
                if k < steps:
                    t += length / speed / steps
            t += 0.6                                        # turn on the spot
        waypoint(traj, t, *a, math.atan2(b[1] - a[1], b[0] - a[0]))   # close the loop
        clear = min(dist_to_route(*a), dist_to_route(*b),
                    dist_to_route((a[0] + b[0]) / 2, (a[1] + b[1]) / 2))
        print(f'{aname}: {speed} m/s ({anim}), ({a[0]:.1f}, {a[1]:.1f}) <-> ({b[0]:.1f}, {b[1]:.1f}), '
              f'{length:.1f} m each way, loop {t:.1f} s, >= {clear:.1f} m from the route')
        return clear

    clearances = []
    for aname, speed, anim, i, ahead, side in ALONGSIDE:
        (x0, y0), (tx, ty), (nx, ny), d = frame(i)
        a = (x0 + tx * ahead + nx * side, y0 + ty * ahead + ny * side)
        b = (a[0] + tx * d, a[1] + ty * d)
        clearances.append(back_and_forth(aname, speed, anim, a, b))

    for aname, i, ahead, side in STANDING:
        (x0, y0), (tx, ty), (nx, ny), d = frame(i)
        x, y = x0 + tx * (ahead + d / 2) + nx * side, y0 + ty * (ahead + d / 2) + ny * side
        yaw = math.atan2(-ny * side, -nx * side)            # facing the trail
        traj = actor(aname, 'stand')
        waypoint(traj, 0.0, x, y, yaw)
        waypoint(traj, 10.0, x, y, yaw)
        clearances.append(dist_to_route(x, y))
        print(f'{aname}: standing at ({x:.1f}, {y:.1f}), {clearances[-1]:.1f} m from the route')

    # The runner: across the trail, beyond the goal (the goal is the last route point)
    rname, speed, anim, beyond, half = CROSSING
    (x0, y0), (tx, ty), (nx, ny), d = frame(len(route) - 2)
    gx, gy = route[-1]
    cx, cy = gx + tx * beyond, gy + ty * beyond
    back_and_forth(rname, speed, anim, (cx - nx * half, cy - ny * half), (cx + nx * half, cy + ny * half))

    if min(clearances) < 2.0:
        print(f'WARNING: someone is only {min(clearances):.1f} m from the route: may block the robot')

    out = WORLDS / f'{name}_walkers_world.sdf'
    header = (f'<?xml version="1.0" ?>\n<!-- GENERATED by src/ugv_sim/tools/add_walkers.py: '
              f'{name}_world.sdf + people. Do not edit. -->\n')
    out.write_text(header + ET.tostring(tree.getroot(), encoding='unicode'))
    shutil.copy(WORLDS / f'{name}_route.txt', WORLDS / f'{name}_walkers_route.txt')
    print(f'wrote {out} and {name}_walkers_route.txt')


if __name__ == '__main__':
    main()
