#!/usr/bin/env python3
"""Turn collected episodes into a training set: height maps + per-cell labels.

For every episode (one driving attempt from a start pose to a target cell):
  height  21 x 21 height map cut from the known terrain at the start pose (exact)
  label   21 x 21 int8: -1 = no information, 0 = reached, 1 = failed to reach
            - every cell the robot drove THROUGH is 0 ("hindsight" labels: it got
              there, so it is reachable); this gives ~10 labels per episode
            - the target cell is 0 if the attempt succeeded, 1 if it got stuck,
              flipped or timed out (overrides the hindsight label)
  target  (row, col) of the target cell, and the outcome (0..3), kept for evaluation

Output: affordance/data/dataset_<split>.npz with arrays height, label, target, outcome,
start (pose), world. Split = terrain names starting with train_ / test_.

Usage:
  python3 affordance/build_dataset.py            # reads affordance/data/episodes/*.npz
"""
import argparse
import glob
from collections import defaultdict
from pathlib import Path

import numpy as np

from costmap import path_cells
from terrain import GRID, Terrain

HERE = Path(__file__).resolve().parent


def episodes(files):
    """Yield (world, start, cell, outcome, traj) for every episode in the chunk files."""
    for f in files:
        d = np.load(f)
        ends = np.cumsum(d['traj_len'])
        starts = ends - d['traj_len']
        for i in range(len(d['outcome'])):
            yield (str(d['world']), d['start'][i], d['cell'][i], int(d['outcome'][i]),
                   d['traj'][starts[i]:ends[i]])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--episodes', type=Path, default=HERE / 'data' / 'episodes')
    ap.add_argument('--terrains', type=Path, default=HERE / 'data' / 'terrains')
    ap.add_argument('--out', type=Path, default=HERE / 'data')
    args = ap.parse_args()

    files = sorted(glob.glob(str(args.episodes / '*.npz')))
    terrains = {}
    out = defaultdict(lambda: defaultdict(list))
    for world, start, cell, outcome, traj in episodes(files):
        if world not in terrains:
            terrains[world] = Terrain.from_meta(args.terrains / world / 'terrain.npz')
        x, y, yaw = float(start[0]), float(start[1]), float(start[5])
        label = np.full((GRID, GRID), -1, np.int8)
        cells = path_cells(traj)
        if len(cells):
            label[cells[:, 0], cells[:, 1]] = 0
        label[cell[0], cell[1]] = 0 if outcome == 0 else 1
        split = 'test' if world.startswith('test') else 'train'
        o = out[split]
        o['height'].append(terrains[world].patch(x, y, yaw))
        o['label'].append(label)
        o['target'].append(cell.astype(np.int8))
        o['outcome'].append(outcome)
        o['start'].append(start)
        o['world'].append(world)

    for split, o in out.items():
        arrays = {k: np.stack(v) if k != 'world' else np.array(v) for k, v in o.items()}
        path = args.out / f'dataset_{split}.npz'
        np.savez_compressed(path, **arrays)
        lab = arrays['label']
        oc = np.bincount(arrays['outcome'], minlength=4)
        print(f'{split}: {len(lab)} episodes from {len(set(o["world"]))} terrains -> {path.name}\n'
              f'   outcomes success/stuck/flipped/timeout = {oc.tolist()}\n'
              f'   labelled cells: {(lab == 0).sum()} reached, {(lab == 1).sum()} failed '
              f'({(lab >= 0).sum() / len(lab):.1f} labels per episode)')


if __name__ == '__main__':
    main()
