#!/usr/bin/env python3
"""Pictures of the trained model on the held-out test terrain (run in vla/.venv: needs onnxruntime).

Figure 1 (predictions): attempts on the test terrain. For each: the height map, the
    model's cost map (P(fail) per cell), and the rules' cost map, with the path driven and
    the target (green = reached, red X = failed). Shows WHERE each judge thinks danger is.
Figure 2 (comparison): how well model and rules separate failed from successful attempts:
    histograms of their scores, coloured by what really happened, plus the ROC curves.

Usage:  vla/.venv/bin/python affordance/plot_predictions.py
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from costmap import path_cost, rule_costmap  # noqa: E402
from scorer import Scorer  # noqa: E402
from terrain import CELL_XY, GRID, MID, RES  # noqa: E402

OUT = HERE / 'data' / 'plots'
EXT = [MID * RES + RES / 2, -MID * RES - RES / 2, -RES / 2, (GRID - 0.5) * RES]


def show(ax, img, title, cmap, vmin, vmax, cell, failed, label):
    im = ax.imshow(img.T[::-1], extent=EXT, cmap=cmap, vmin=vmin, vmax=vmax)
    ty, tx = (MID - cell[0]) * RES, cell[1] * RES
    ax.plot([0, ty], [0, tx], 'w--', lw=1)
    ax.plot(ty, tx, 'X' if failed else 'o', color='red' if failed else 'lime', ms=13, mec='k')
    ax.plot(0, 0, '^', color='royalblue', ms=12, mec='k')
    ax.set_title(title, fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])
    if label:
        ax.set_ylabel(label, fontsize=10)
    return im


def roc(score, pos):
    order = np.argsort(-score)
    tp = np.cumsum(pos[order]) / max(pos.sum(), 1)
    fp = np.cumsum(~pos[order]) / max((~pos).sum(), 1)
    return np.r_[0, fp], np.r_[0, tp]


def main():
    d = np.load(HERE / 'data' / 'dataset_test.npz')
    model = Scorer(str(HERE / 'models' / 'affordance.onnx'))
    rules = Scorer('rules')
    metrics = json.loads((HERE / 'models' / 'metrics.json').read_text())
    H, T, O = d['height'], d['target'], d['outcome']
    ones = np.ones((GRID, GRID), np.float32)
    m_maps = [model(h, ones) for h in H]
    r_maps = [rule_costmap(h) for h in H]
    lines = [np.stack([np.zeros(2), CELL_XY[r, c]]) for r, c in T]
    m_score = np.array([path_cost(m, ln) for m, ln in zip(m_maps, lines)])
    r_score = np.array([path_cost(r, ln) for r, ln in zip(r_maps, lines)])
    failed = O > 0

    # Figure 1: 4 failed + 4 successful attempts, 3 rows (height, model, rules)
    rng = np.random.default_rng(1)
    idx = list(rng.choice(np.nonzero(failed)[0], 4, replace=False)) + \
        list(rng.choice(np.nonzero(~failed)[0], 4, replace=False))
    fig, axes = plt.subplots(3, 8, figsize=(24, 10.5))
    for j, i in enumerate(idx):
        what = 'FAILED' if failed[i] else 'reached'
        a = show(axes[0, j], H[i], f'{what}', 'terrain', -0.8, 0.8, T[i], failed[i],
                 'height map' if j == 0 else None)
        b = show(axes[1, j], m_maps[i], f'model score {m_score[i]:.2f} '
                 f'({"unsafe" if m_score[i] >= model.threshold else "safe"})', 'RdYlGn_r', 0,
                 2 * model.threshold, T[i], failed[i], 'learned model\nP(fail)' if j == 0 else None)
        c = show(axes[2, j], r_maps[i], f'rules score {r_score[i]:.2f} '
                 f'({"unsafe" if r_score[i] >= 1 else "safe"})', 'RdYlGn_r', 0, 2, T[i], failed[i],
                 'hand-written\nrules' if j == 0 else None)
    fig.colorbar(a, ax=axes[0], fraction=0.01, label='height (m)')
    fig.colorbar(b, ax=axes[1], fraction=0.01, label=f'P(fail), threshold {model.threshold:.2f}')
    fig.colorbar(c, ax=axes[2], fraction=0.01, label='rule cost, threshold 1')
    fig.suptitle('Held-out test terrain: robot (blue triangle) tries to reach the target along the '
                 'dashed line. Left 4 = really failed (red X), right 4 = really reached (green).\n'
                 'Score = worst cell on the line; red cells = judged dangerous.', fontsize=13)
    fig.savefig(OUT / 'test_predictions.png', dpi=60)
    plt.close(fig)

    # Figure 2: score distributions + ROC
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for ax, sc, thr, name in [(axes[0], m_score, model.threshold, 'learned model: P(fail)'),
                              (axes[1], r_score, 1.0, 'hand-written rules: cost')]:
        bins = np.linspace(0, np.percentile(sc, 99) * 1.05 + 1e-6, 30)
        ax.hist(sc[~failed], bins, color='seagreen', alpha=0.7, label=f'reached ({(~failed).sum()})')
        ax.hist(sc[failed], bins, color='crimson', alpha=0.7, label=f'failed ({failed.sum()})')
        ax.axvline(thr, color='k', ls='--', label=f'threshold {thr:.2f}')
        ax.set_title(name)
        ax.set_xlabel('score of the attempted path')
        ax.legend()
    for sc, name, col in [(m_score, f'learned model (AUROC {metrics["auroc_model_line"]:.2f})', 'C0'),
                          (r_score, f'rules (AUROC {metrics["auroc_rules_line"]:.2f})', 'C1')]:
        axes[2].plot(*roc(sc, failed), color=col, lw=2, label=name)
    axes[2].plot([0, 1], [0, 1], 'k:', label='coin flip (0.50)')
    axes[2].set_xlabel('good paths wrongly rejected')
    axes[2].set_ylabel('failing paths correctly caught')
    axes[2].set_title('ROC: higher and further left is better')
    axes[2].legend(loc='lower right')
    fig.suptitle(f'Held-out terrain test_0: {len(O)} attempts. Good judge = red and green '
                 f'histograms well separated.', fontsize=13)
    fig.tight_layout()
    fig.savefig(OUT / 'test_comparison.png', dpi=70)
    plt.close(fig)
    print(f'wrote {OUT}/test_predictions.png and test_comparison.png')


if __name__ == '__main__':
    main()
