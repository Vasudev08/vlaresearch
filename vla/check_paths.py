"""Offline test of the planner + path checker on frames saved by the dataset logger.

For each frame it loads rgb/NNNNNN.png, depth/NNNNNN.npy and the true pose from
samples.csv, picks a goal (by default 8 m straight ahead of the robot), runs
VAMOS + the path checker, and saves a debug image to vla/outputs/checked/:
  left:  camera view; red tint = too steep/tall, green/red lines = VAMOS paths
         that are safe/blocked, yellow = the path the robot would drive,
         magenta ring = goal
  right: top-down view; red dots = obstacles, blue box = robot

    vla/check_paths.sh datasets/run1                 # every 5th frame
    vla/check_paths.sh datasets/run1 --frames 20 25  # specific frames
    vla/check_paths.sh datasets/run1 --goal 9 0      # a fixed world goal
    vla/check_paths.sh datasets/run1 --no-vamos      # checker + arcs only (fast)
"""
import argparse
import csv
import math
import time
from pathlib import Path

import numpy as np
from PIL import Image

import navigation_planner as nav

VLA_DIR = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('dataset', help='folder written by scripts/log_dataset.sh')
    ap.add_argument('--frames', nargs='*', type=int, help='frame indices (default: every 5th)')
    ap.add_argument('--goal', nargs=2, type=float, metavar=('X', 'Y'),
                    help='world goal (default: 8 m straight ahead in each frame)')
    ap.add_argument('--instruction', default='')
    ap.add_argument('--no-vamos', action='store_true', help="don't load the model")
    ap.add_argument('--quant', default='8bit', choices=['8bit', '4bit', 'none'])
    ap.add_argument('--out', default=str(VLA_DIR / 'outputs' / 'checked'))
    args = ap.parse_args()

    ds = Path(args.dataset)
    rows = {int(r['index']): r for r in csv.DictReader(open(ds / 'samples.csv'))}
    frames = args.frames if args.frames else sorted(rows)[::5]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    vamos_fn = None
    if not args.no_vamos:
        import vamos_paths
        model, processor = vamos_paths.load_model(str(VLA_DIR / 'models' / 'vamos'), args.quant)

        def vamos_fn(image, goal_px, instruction):
            return vamos_paths.predict_paths(model, processor, image, goal_px, instruction,
                                             samples=10, temperature=0.3)[1]

    for i in frames:
        r = rows[i]
        pose = {k: float(r[k]) for k in ('x', 'y', 'z', 'roll', 'pitch', 'yaw')}
        goal = args.goal or (pose['x'] + 8 * math.cos(pose['yaw']),
                             pose['y'] + 8 * math.sin(pose['yaw']))
        rgb = Image.open(ds / 'rgb' / f'{i:06d}.png').convert('RGB')
        depth = np.load(ds / 'depth' / f'{i:06d}.npy')
        t0 = time.time()
        res = nav.plan(rgb, depth, pose, goal, vamos_fn, args.instruction)
        res['debug'].save(out / f'{i:06d}.png')
        cands = res['candidates']
        print(f"frame {i:3d}: {res['status']:8s} via {res['source'] or '-':6s} "
              f"{sum(c['safe'] for c in cands)}/{len(cands)} candidates safe  "
              f"({time.time() - t0:.1f} s) -> {out / f'{i:06d}.png'}")


if __name__ == '__main__':
    main()
