"""Build a height map of the ground around the robot from its depth camera and 3D lidar.

Why not use one sensor frame? Neither sensor sees the whole 5 x 5 m area in front:
  - 3D lidar (16 beams, +-15 deg, ~1.3 m up): its lowest beam reaches the ground ~4.9 m away
  - depth camera (60 deg wide, 0.65 m up): sees the ground from ~1.5 m to ~10 m, ahead only
So we keep a world-fixed grid (10 cm cells) and add every frame into it at the pose the
robot had when the frame was taken. Ground the robot has already looked at stays in the
map as it drives closer. Each cell stores the HIGHEST point seen in it (obstacles win).

`patch(pose)` cuts out the 21 x 21 grid the affordance model expects. Grid convention
(must match affordance/terrain.py): 0.25 m cells, robot at column 0 / middle row, x ahead,
row 0 = 2.5 m to the robot's left; heights relative to the ground under the robot.

Sensor mounting (model frame = vehicle_blue's origin) must match ugv_world.sdf:
  chassis link at (-0.151, 0, 0.175); depth camera at chassis + (1.07, 0, 0.15);
  lidar3d at chassis + (-0.3, 0, 0.8)
"""
import math

import numpy as np

GRID, RES, MID = 21, 0.25, 10           # affordance grid (see affordance/terrain.py)
CELL = 0.10                              # world map resolution (m)
SIZE = 100.0                             # world map covers +-SIZE/2 (m)
BASE_Z = 0.34                            # model origin above the ground on flat terrain
HFOV = 1.047                             # depth camera horizontal field of view (rad)
DEPTH_IN_MODEL = np.array([0.919, 0.0, 0.325])
LIDAR_IN_MODEL = np.array([-0.451, 0.0, 0.975])
MAX_RANGE = 12.0                         # ignore returns further than this (m)


def rotation(roll, pitch, yaw):
    """Model frame -> world frame (R = Rz(yaw) Ry(pitch) Rx(roll), as in ROS)."""
    cr, sr, cp, sp, cy, sy = (math.cos(roll), math.sin(roll), math.cos(pitch),
                              math.sin(pitch), math.cos(yaw), math.sin(yaw))
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def depth_to_sensor_points(depth, stride=2):
    """Depth image (metres) -> points in the camera frame (x forward, y left, z up)."""
    d = depth[::stride, ::stride]
    h, w = depth.shape
    f = w / 2 / math.tan(HFOV / 2)
    v, u = np.mgrid[0:h:stride, 0:w:stride].astype(np.float32)
    ok = np.isfinite(d) & (d > 0.2) & (d < MAX_RANGE)
    d, u, v = d[ok], u[ok], v[ok]
    return np.stack([d, -(u - w / 2) * d / f, -(v - h / 2) * d / f], -1)


class HeightMapper:
    def __init__(self):
        n = int(SIZE / CELL)
        self.n = n
        self.top = np.full((n, n), -np.inf, np.float32)   # highest point per cell

    def add(self, sensor_points, sensor_in_model, pose):
        """Add points (N, 3) given in a sensor frame, with the robot at `pose`.

        pose: dict with x, y, z, roll, pitch, yaw (world frame, model origin)."""
        if len(sensor_points) == 0:
            return
        rng = np.linalg.norm(sensor_points, axis=1)
        p = sensor_points[(rng > 0.3) & (rng < MAX_RANGE)] + sensor_in_model
        R = rotation(pose['roll'], pose['pitch'], pose['yaw'])
        world = p @ R.T + [pose['x'], pose['y'], pose['z']]
        ij = np.floor((world[:, :2] + SIZE / 2) / CELL).astype(int)
        ok = (ij >= 0).all(1) & (ij < self.n).all(1)
        np.maximum.at(self.top, (ij[ok, 1], ij[ok, 0]), world[ok, 2].astype(np.float32))

    def add_depth(self, depth, pose):
        self.add(depth_to_sensor_points(depth), DEPTH_IN_MODEL, pose)

    def add_lidar(self, points, pose):
        self.add(points, LIDAR_IN_MODEL, pose)

    def patch(self, pose, samples=3):
        """(height, known): 21 x 21 arrays for the affordance model, at the robot's pose."""
        off = (np.arange(samples) + 0.5) / samples * RES - RES / 2
        cols, rows = np.meshgrid(np.arange(GRID), np.arange(GRID))
        cx, cy = cols * RES, (MID - rows) * RES                       # cell centres, robot frame
        ox, oy = np.meshgrid(off, off)
        px = cx[..., None] + ox.ravel()                               # (21, 21, samples^2)
        py = cy[..., None] + oy.ravel()
        c, s = math.cos(pose['yaw']), math.sin(pose['yaw'])
        wx, wy = pose['x'] + c * px - s * py, pose['y'] + s * px + c * py
        i = np.clip(np.floor((wy + SIZE / 2) / CELL).astype(int), 0, self.n - 1)
        j = np.clip(np.floor((wx + SIZE / 2) / CELL).astype(int), 0, self.n - 1)
        top = self.top[i, j].max(axis=-1)
        known = np.isfinite(top)
        ground = pose['z'] - BASE_Z
        height = np.where(known, top - ground, 0.0).astype(np.float32)
        return height, known.astype(np.float32)
