"""Cost maps on the 21 x 21 affordance grid, and scoring paths on them (numpy only).

A cost map has one value per cell: how bad it is for the robot to drive to that cell
(learned model: probability of failing to reach it). Paths are scored the VAMOS way
(upstream vlm_trajectory_predictor.traversability_estimator): sample the path densely,
take the WORST cell it touches; the best path is the one with the lowest score.

`rule_costmap` turns the hand-written checker's rules (vla/navigation_planner.py: surfaces
steeper than 32 deg or steps over 0.15 m are obstacles, keep the robot's body clear) into a
cost map, so the old checker and the learned model can be compared on the same data.
"""
import math

import numpy as np

from terrain import GRID, MID, RES

MAX_SLOPE_DEG = 32.0
MAX_STEP = 0.15
BODY_RADIUS = 0.6      # cells within this distance of the path centre must be clear (m)


def rule_costmap(height, known=None):
    """Soft version of the hand-written rules. >= 1 means 'obstacle' by the old checker.

    cost = max(slope / 32 deg, step / 0.15 m), then spread over the robot's body width
    (a cell is as bad as the worst cell within BODY_RADIUS), because the old checker
    rejects a path when any obstacle is within its corridor.
    """
    h = np.asarray(height, np.float32)
    gy, gx = np.gradient(h, RES)
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    # step = biggest height jump to any of the 4 direct neighbours (edges padded)
    p = np.pad(h, 1, mode='edge')
    step = np.max([np.abs(h - p[1 + dr:1 + dr + GRID, 1 + dc:1 + dc + GRID])
                   for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]], axis=0)
    cost = np.maximum(slope / MAX_SLOPE_DEG, step / MAX_STEP)
    if known is not None:
        cost = np.where(np.asarray(known) > 0.5, cost, 0.0)   # unseen: no evidence
    return dilate_max(cost, BODY_RADIUS)


def dilate_max(cost, radius):
    """Each cell becomes the max over cells within `radius` metres (a disk max-filter)."""
    r = int(math.floor(radius / RES))
    out = cost.copy()
    for dr in range(-r, r + 1):
        for dc in range(-r, r + 1):
            if (dr * dr + dc * dc) * RES * RES > radius * radius + 1e-9 or (dr == 0 and dc == 0):
                continue
            shifted = np.zeros_like(cost)
            rs, re = max(dr, 0), GRID + min(dr, 0)
            cs, ce = max(dc, 0), GRID + min(dc, 0)
            shifted[rs - dr:re - dr, cs - dc:ce - dc] = cost[rs:re, cs:ce]
            out = np.maximum(out, shifted)
    return out


def path_cells(path_xy, step=RES / 3):
    """Robot-frame path (N, 2) -> unique (row, col) cells it passes through, inside the grid.

    The path is densified so no cell is skipped. Points behind the robot or outside the
    map are ignored (the map can't say anything about them).
    """
    p = np.asarray(path_xy, np.float64)
    if len(p) == 1:
        dense = p
    else:
        pts = [p[0]]
        for a, b in zip(p[:-1], p[1:]):
            n = max(1, int(np.ceil(np.linalg.norm(b - a) / step)))
            pts += [a + (b - a) * t for t in np.linspace(0, 1, n + 1)[1:]]
        dense = np.array(pts)
    rows = np.round(MID - dense[:, 1] / RES).astype(int)
    cols = np.round(dense[:, 0] / RES).astype(int)
    ok = (rows >= 0) & (rows < GRID) & (cols >= 0) & (cols < GRID)
    cells = np.unique(np.stack([rows[ok], cols[ok]], -1), axis=0)
    return cells


def path_cost(cost, path_xy):
    """VAMOS scoring: the worst cost along the path (0 if the path never enters the map)."""
    cells = path_cells(path_xy)
    if len(cells) == 0:
        return 0.0
    return float(cost[cells[:, 0], cells[:, 1]].max())
