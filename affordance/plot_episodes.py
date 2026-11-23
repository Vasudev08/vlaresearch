#!/usr/bin/env python3
"""Pictures of the collected data, to see what the robots did and what the model learns from.

Figure 1 (overview): one terrain's slope map with every attempt drawn on it
    green = reached its target, red = stuck, magenta = flipped, orange = timeout
Figure 2 (examples): a few attempts as the model sees them: the 21 x 21 height map around
    the robot, the path it drove, and the labels (green = reached, red X = failed target)

Usage:
  python3 affordance/plot_episodes.py [--terrain train_0] [--out affordance/data/plots]
"""
import argparse
import glob
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from build_dataset import episodes  # noqa: E402
from costmap import path_cells  # noqa: E402
from terrain import GRID, MID, RES, Terrain, robot_to_world  # noqa: E402

COLORS = {0: 'lime', 1: 'red', 2: 'magenta', 3: 'orange'}
NAMES = {0: 'reached', 1: 'stuck', 2: 'flipped', 3: 'timeout'}


def overview(terrain, eps, path, title):
    gy, gx = np.gradient(terrain.z, terrain.step)
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    fig, ax = plt.subplots(figsize=(11, 10))
    h = terrain.half
    im = ax.imshow(slope, extent=[-h, h, -h, h], cmap='gray_r', vmax=60)
    plt.colorbar(im, ax=ax, fraction=0.04, label='terrain slope (deg)')
    for _, start, _, outcome, traj in eps:
        w = robot_to_world(traj, start[[0, 1, 5]])
        ax.plot(w[:, 0], w[:, 1], color=COLORS[outcome], lw=1.2, alpha=0.85)
        if outcome:
            ax.plot(w[-1, 0], w[-1, 1], 'x', color=COLORS[outcome], ms=7, mew=2)
    counts = np.bincount([e[3] for e in eps], minlength=4)
    ax.legend(handles=[plt.Line2D([], [], color=COLORS[k], lw=3, label=f'{NAMES[k]} ({counts[k]})')
                       for k in COLORS], loc='upper right', fontsize=11)
    ax.set_title(title, fontsize=13)
    ax.set_xlabel('x (m)')
    ax.set_ylabel('y (m)')
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)


def examples(terrain, eps, path, n=8, seed=0):
    rng = np.random.default_rng(seed)
    fails = [e for e in eps if e[3] > 0]
    oks = [e for e in eps if e[3] == 0]
    pick = (list(rng.permutation(len(fails))[:n // 2]), list(rng.permutation(len(oks))[:n - n // 2]))
    chosen = [fails[i] for i in pick[0]] + [oks[i] for i in pick[1]]
    fig, axes = plt.subplots(2, (len(chosen) + 1) // 2, figsize=(4.2 * ((len(chosen) + 1) // 2), 8.4))
    for ax, (_, start, cell, outcome, traj) in zip(axes.ravel(), chosen):
        patch = terrain.patch(start[0], start[1], start[5])
        # draw with x (ahead) pointing UP, like the robot's view from above
        ext = [MID * RES + RES / 2, -MID * RES - RES / 2, -RES / 2, (GRID - 0.5) * RES]
        im = ax.imshow(patch.T[::-1], extent=[ext[0], ext[1], ext[2], ext[3]], cmap='terrain',
                       vmin=-0.8, vmax=0.8)
        cells = path_cells(traj)
        if len(cells):
            ys, xs = (MID - cells[:, 0]) * RES, cells[:, 1] * RES
            ax.scatter(ys, xs, s=40, facecolors='none', edgecolors='lime', lw=1.5)
        ax.plot(traj[:, 1], traj[:, 0], color='k', lw=2)
        ty, tx = (MID - cell[0]) * RES, cell[1] * RES
        ax.plot(ty, tx, 'X' if outcome else 'o', color='red' if outcome else 'lime', ms=14, mec='k')
        ax.plot(0, 0, '^', color='royalblue', ms=14, mec='k')
        ax.set_xlim(ext[0], ext[1])
        ax.set_ylim(ext[2], ext[3])
        ax.set_title(f'{NAMES[outcome]}, start tilt {np.degrees(np.abs(start[3:5]).max()):.0f} deg')
        ax.set_xlabel('left  <-  y (m)  ->  right')
        ax.set_ylabel('ahead x (m)')
    fig.colorbar(im, ax=axes, fraction=0.02, label='height relative to robot (m)')
    fig.suptitle('What the model sees: height map around the robot (blue triangle), the path '
                 'driven (black),\nreached cells (green circles = label 0), target (green dot = '
                 'reached, red X = failed = label 1)', fontsize=12)
    fig.savefig(path, dpi=75)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--episodes', type=Path, default=HERE / 'data' / 'episodes')
    ap.add_argument('--terrains', type=Path, default=HERE / 'data' / 'terrains')
    ap.add_argument('--terrain', default='train_0')
    ap.add_argument('--out', type=Path, default=HERE / 'data' / 'plots')
    args = ap.parse_args()
    files = sorted(glob.glob(str(args.episodes / f'{args.terrain}_*.npz')))
    eps = list(episodes(files))
    if not eps:
        sys.exit(f'no episodes for {args.terrain} in {args.episodes}')
    terrain = Terrain.from_meta(args.terrains / args.terrain / 'terrain.npz')
    args.out.mkdir(parents=True, exist_ok=True)
    overview(terrain, eps, args.out / f'{args.terrain}_overview.png',
             f'{args.terrain}: {len(eps)} driving attempts on the slope map')
    examples(terrain, eps, args.out / f'{args.terrain}_examples.png')
    print(f'wrote {args.out}/{args.terrain}_overview.png and _examples.png ({len(eps)} episodes)')


if __name__ == '__main__':
    main()
