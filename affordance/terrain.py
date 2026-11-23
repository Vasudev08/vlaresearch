"""Terrain heights and robot-centred height maps (numpy only, no ROS, no torch).

Shared by the data collector (system Python + ROS 2), the trainer (vla/.venv) and the
planning server, so it must stay dependency-free apart from numpy and Pillow.

The height map ("patch") uses the same grid as upstream VAMOS's affordance model
(vamos_ws/src/vamos/nodes/value_query.py):

    21 x 21 cells, 0.25 m each. The robot sits at column 0, middle row (row 10),
    facing along +columns. So the map covers x = 0 .. 5 m ahead and y = +2.5 .. -2.5 m
    (row 0 = 2.5 m to the robot's LEFT, row 20 = 2.5 m to its RIGHT).

    cell (row, col)  <->  robot-frame point (x, y) = (col * RES, (MID - row) * RES)

The patch frame is yaw-aligned with the robot but level (gravity stays "down"), and
heights are relative to the ground directly under the robot. A slope therefore shows up
as a gradient in the patch, and a step as a jump.
"""
from pathlib import Path

import numpy as np
from PIL import Image

GRID = 21          # cells per side
RES = 0.25         # metres per cell
MID = GRID // 2    # row of the robot (10)

# Robot-frame (x, y) of every cell centre, shape (GRID, GRID, 2)
_cols, _rows = np.meshgrid(np.arange(GRID), np.arange(GRID))
CELL_XY = np.stack([_cols * RES, (MID - _rows) * RES], axis=-1).astype(np.float32)


def xy_to_cell(x, y):
    """Robot-frame point -> (row, col) of the cell containing it (may be off-grid)."""
    return int(round(MID - y / RES)), int(round(x / RES))


def cell_in_grid(row, col):
    return 0 <= row < GRID and 0 <= col < GRID


def robot_to_world(xy, pose):
    """Points (..., 2) in the robot's yaw frame -> world (x, y). pose = (x, y, yaw)."""
    c, s = np.cos(pose[2]), np.sin(pose[2])
    x, y = xy[..., 0], xy[..., 1]
    return np.stack([pose[0] + c * x - s * y, pose[1] + s * x + c * y], axis=-1)


def world_to_robot(xy, pose):
    """World points (..., 2) -> robot yaw frame."""
    c, s = np.cos(pose[2]), np.sin(pose[2])
    dx, dy = xy[..., 0] - pose[0], xy[..., 1] - pose[1]
    return np.stack([c * dx + s * dy, -s * dx + c * dy], axis=-1)


class Terrain:
    """A Gazebo heightmap: a square 16-bit PNG stretched over size_xy x size_xy metres.

    Gazebo's convention (checked against the simulator in affordance/README.md):
      - the terrain is centred on the world origin
      - image column 0 is the -x edge, image row 0 is the +y edge
      - pixel value 0..max maps to height 0..size_z
    """

    def __init__(self, png_path, size_xy, size_z):
        img = np.asarray(Image.open(png_path)).astype(np.float64)
        if img.ndim == 3:
            img = img[..., 0]
        full = 65535.0 if img.max() > 255 else 255.0
        self.z = (img / full * size_z).astype(np.float32)   # [row, col] heights (m)
        self.n = self.z.shape[0]
        self.size = float(size_xy)
        self.step = self.size / (self.n - 1)                # metres between pixels
        self.half = self.size / 2

    @classmethod
    def from_meta(cls, meta_path):
        """Load a terrain written by make_terrains.py (a .npz with the png path and sizes)."""
        meta = dict(np.load(meta_path, allow_pickle=True))
        png = Path(meta_path).with_name(str(meta['png']))
        return cls(png, float(meta['size_xy']), float(meta['size_z']))

    def height(self, x, y):
        """Ground height (m) at world points, bilinear like Gazebo's triangle mesh (close)."""
        x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
        c = np.clip((x + self.half) / self.step, 0, self.n - 1.000001)
        r = np.clip((self.half - y) / self.step, 0, self.n - 1.000001)
        c0, r0 = np.floor(c).astype(int), np.floor(r).astype(int)
        fc, fr = c - c0, r - r0
        z = self.z
        return ((1 - fr) * ((1 - fc) * z[r0, c0] + fc * z[r0, c0 + 1])
                + fr * ((1 - fc) * z[r0 + 1, c0] + fc * z[r0 + 1, c0 + 1])).astype(np.float32)

    def inside(self, x, y, margin=0.0):
        return abs(x) < self.half - margin and abs(y) < self.half - margin

    def patch(self, x, y, yaw, samples=3):
        """21 x 21 height map around a robot at world (x, y) facing yaw.

        Each cell is the MAX of samples x samples points inside it, so thin walls and
        sharp step edges are not missed between cell centres.
        """
        off = (np.arange(samples) + 0.5) / samples * RES - RES / 2
        ox, oy = np.meshgrid(off, off)
        pts = CELL_XY[:, :, None, :] + np.stack([ox.ravel(), oy.ravel()], -1)[None, None]
        world = robot_to_world(pts, (x, y, yaw))
        h = self.height(world[..., 0], world[..., 1]).max(axis=-1)
        return (h - self.height(x, y)).astype(np.float32)
