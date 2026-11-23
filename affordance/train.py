#!/usr/bin/env python3
"""Train the affordance model on dataset_train.npz, evaluate on dataset_test.npz, export ONNX.

Run in the VLA environment (it has torch with CUDA):
    affordance/train.sh                      # = vla/.venv/bin/python affordance/train.py

Training details:
  - Loss: binary cross-entropy only on labelled cells (label >= 0). Failures are rare,
    so they are weighted up (pos_weight = #reached / #failed, capped).
  - Augmentation: left-right mirror (flip rows of map and labels together), small height
    noise, and random "unseen" blocks (known = 0) so the model copes with the holes a
    real sensor map has.
  - Validation set = one training terrain (default train_5) held out of training; the
    decision threshold is chosen there (best balanced accuracy), never on the test set.
  - Test set = episodes on a terrain never seen in training (test_0).

Evaluation (on the test terrain, target cells only, i.e. the attempted goal):
  - AUROC: how well the score separates attempts that failed from ones that succeeded
    (1.0 perfect, 0.5 coin flip). Compared for
      rules   hand-written checker as a cost map (costmap.rule_costmap), worst cell on
              the straight line to the target
      model   learned cost map, worst cell on the same line (how the planner uses it)
  - Accuracy at the decision thresholds: model at the validation-chosen threshold; rules at
    their designed threshold (cost >= 1) and at a validation-tuned one (fair comparison).

Outputs in affordance/models/: affordance.onnx, affordance.pt, metrics.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from costmap import path_cost, rule_costmap  # noqa: E402
from model import AffordanceNet, Exported  # noqa: E402
from terrain import CELL_XY, GRID  # noqa: E402


def load(path, worlds=None, exclude=False):
    """(height, label, target, outcome) arrays, optionally only (or all but) some terrains."""
    d = np.load(path)
    keep = np.ones(len(d['outcome']), bool)
    if worlds:
        keep = np.isin(d['world'], worlds)
        keep = ~keep if exclude else keep
    return (d['height'][keep].astype(np.float32), d['label'][keep].astype(np.float32),
            d['target'][keep], d['outcome'][keep])


def best_threshold(score, failed):
    """Threshold with the best balanced accuracy (mean of both recalls)."""
    best, best_t = -1.0, 0.5
    for t in np.unique(np.quantile(score, np.linspace(0, 1, 201))):
        pred = score >= t
        bal = 0.5 * ((pred & failed).sum() / max(failed.sum(), 1)
                     + (~pred & ~failed).sum() / max((~failed).sum(), 1))
        if bal > best:
            best, best_t = bal, float(t)
    return best_t


def augment(h, known, y, gen):
    """h, known, y: (B, 21, 21) tensors on the device."""
    B = h.shape[0]
    flip = torch.rand(B, device=h.device, generator=gen) < 0.5
    h = torch.where(flip[:, None, None], h.flip(1), h)
    y = torch.where(flip[:, None, None], y.flip(1), y)
    h = h + 0.02 * torch.randn(h.shape, device=h.device, generator=gen)
    # random unseen rectangles in ~half the samples
    for i in torch.nonzero(torch.rand(B, device=h.device, generator=gen) < 0.5).flatten().tolist():
        r0, c0 = np.random.randint(0, GRID, 2)
        hr, wc = np.random.randint(2, 9, 2)
        known[i, r0:r0 + hr, c0:c0 + wc] = 0
    return h * known, known, y


def auroc(score, positive):
    """Area under the ROC curve, rank-based (no sklearn needed)."""
    score, positive = np.asarray(score, np.float64), np.asarray(positive, bool)
    n_pos, n_neg = positive.sum(), (~positive).sum()
    if n_pos == 0 or n_neg == 0:
        return float('nan')
    order = np.argsort(score)
    ranks = np.empty(len(score))
    ranks[order] = np.arange(1, len(score) + 1)
    # average ranks of ties
    for v in np.unique(score):
        tie = score == v
        if tie.sum() > 1:
            ranks[tie] = ranks[tie].mean()
    return float((ranks[positive].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def target_scores(net, height, target, device):
    """Per attempt: (model score, rules score) = worst cost on the line to the target."""
    net.eval()
    with torch.no_grad():
        x = torch.tensor(np.stack([height, np.ones_like(height)], 1), device=device)
        prob = torch.sigmoid(net(x)).cpu().numpy()
    model_line, rules_line = [], []
    for i in range(len(height)):
        r, c = target[i]
        line = np.stack([np.zeros(2), CELL_XY[r, c]])
        model_line.append(path_cost(prob[i], line))
        rules_line.append(path_cost(rule_costmap(height[i]), line))
    return np.array(model_line), np.array(rules_line)


def evaluate(net, height, target, outcome, device, thr_model=0.5, thr_rules=1.0):
    """Scores for the attempted target cells: model vs hand-written rules."""
    failed = outcome > 0
    model_line, rules_line = target_scores(net, height, target, device)

    def acc(pred):
        tp, tn = (pred & failed).sum(), (~pred & ~failed).sum()
        return dict(accuracy=float((tp + tn) / len(failed)),
                    recall_fail=float(tp / max(failed.sum(), 1)),          # failures caught
                    recall_ok=float(tn / max((~failed).sum(), 1)))         # good targets kept
    return {
        'n': int(len(failed)), 'n_failed': int(failed.sum()),
        'auroc_model_line': auroc(model_line, failed),
        'auroc_rules_line': auroc(rules_line, failed),
        'threshold_model': thr_model, 'threshold_rules_tuned': thr_rules,
        'model': acc(model_line >= thr_model),
        'rules_designed': acc(rules_line >= 1.0),
        'rules_tuned': acc(rules_line >= thr_rules),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', type=Path, default=HERE / 'data')
    ap.add_argument('--out', type=Path, default=HERE / 'models')
    ap.add_argument('--epochs', type=int, default=40)
    ap.add_argument('--batch', type=int, default=256)
    ap.add_argument('--lr', type=float, default=2e-3)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--val', nargs='+', default=['train_5'], help='terrains held out for validation')
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    h_tr, y_tr, _, _ = load(args.data / 'dataset_train.npz', args.val, exclude=True)
    h_va, _, t_va, o_va = load(args.data / 'dataset_train.npz', args.val)
    h_te, y_te, t_te, o_te = load(args.data / 'dataset_test.npz')
    n_pos, n_neg = (y_tr == 1).sum(), (y_tr == 0).sum()
    pos_weight = float(min(n_neg / max(n_pos, 1), 3.0))   # small: keep probabilities honest
    print(f'device {device}; train {len(h_tr)} episodes ({n_neg} reached / {n_pos} failed labels, '
          f'pos_weight {pos_weight:.1f}); val {len(h_va)}, test {len(h_te)} episodes')

    H = torch.tensor(h_tr, device=device)
    Y = torch.tensor(y_tr, device=device)
    net = AffordanceNet().to(device)
    print(f'model: {sum(p.numel() for p in net.parameters())} parameters')
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * ((len(H) + args.batch - 1) // args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=steps)
    gen = torch.Generator(device=device).manual_seed(args.seed)
    pw = torch.tensor(pos_weight, device=device)

    t0 = time.time()
    for epoch in range(args.epochs):
        net.train()
        perm = torch.randperm(len(H), device=device, generator=gen)
        total = 0.0
        for b in range(0, len(H), args.batch):
            idx = perm[b:b + args.batch]
            h, known, y = augment(H[idx].clone(), torch.ones_like(H[idx]), Y[idx].clone(), gen)
            logits = net(torch.stack([h, known], 1))
            mask = y >= 0
            loss = F.binary_cross_entropy_with_logits(logits[mask], y[mask], pos_weight=pw)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * len(idx)
        if epoch % 10 == 9 or epoch == args.epochs - 1:
            m = evaluate(net, h_te, t_te, o_te, device)
            print(f'epoch {epoch + 1:3d}  loss {total / len(H):.4f}  test AUROC model '
                  f'{m["auroc_model_line"]:.3f} (rules {m["auroc_rules_line"]:.3f})  '
                  f'[{time.time() - t0:.0f} s]', flush=True)

    # Pick the decision thresholds on the validation terrain, then evaluate on test
    m_va, r_va = target_scores(net, h_va, t_va, device)
    if len(o_va) and (o_va > 0).any():
        thr_m, thr_r = best_threshold(m_va, o_va > 0), best_threshold(r_va, o_va > 0)
    else:
        print('No validation failures: using default thresholds 0.5 / 1.0')
        thr_m, thr_r = 0.5, 1.0
    metrics = evaluate(net, h_te, t_te, o_te, device, thr_m, thr_r)
    args.out.mkdir(parents=True, exist_ok=True)
    torch.save(net.state_dict(), args.out / 'affordance.pt')
    net.eval().cpu()
    torch.onnx.export(Exported(net), torch.zeros(1, 2, GRID, GRID), args.out / 'affordance.onnx',
                      input_names=['height_known'], output_names=['fail_prob'],
                      dynamic_axes={'height_known': {0: 'n'}, 'fail_prob': {0: 'n'}}, dynamo=False)
    metrics.update(train_episodes=len(h_tr), epochs=args.epochs, pos_weight=pos_weight)
    (args.out / 'metrics.json').write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))
    print(f'saved {args.out / "affordance.onnx"}')


if __name__ == '__main__':
    main()
