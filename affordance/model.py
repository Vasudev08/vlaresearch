"""The affordance network: height map -> per-cell probability of failing to reach it.

Input  (N, 2, 21, 21): channel 0 = height relative to the robot (m), channel 1 = known
                       mask (1 measured, 0 unseen; unseen heights should be 0).
Output (N, 21, 21):    logits; sigmoid = P(robot fails to reach that cell).

Design, in plain words:
  - Two extra input channels hold each cell's (x, y) position ("CoordConv"). The robot is
    always at the same spot, so the net can learn "this cell is far / to the side".
  - A stack of 3x3 convolutions with growing dilation (1, 2, 4, 8, 1) sees ~31 cells
    across, more than the whole map: whether a far cell is reachable depends on the
    terrain all the way from the robot to it.
  - ~40k parameters: runs in well under a millisecond, trains in minutes.
  - Hand-made feature channels: slope (deg / 32), step height (m / 0.15), and the worst of
    the two within ~0.5 m (the robot's body width): the same quantities as the old
    checker's rules. With little data (a few hundred failures) the
    net would otherwise have to rediscover them; this way it learns how much they matter
    for this robot and what the rules miss (combinations, context along the path).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from terrain import CELL_XY, RES

HEIGHT_CLIP = 2.0   # metres; anything higher/lower than this is equally impossible


class AffordanceNet(nn.Module):
    def __init__(self, width=32):
        super().__init__()
        xy = torch.tensor(CELL_XY).permute(2, 0, 1) / 5.0        # (2, 21, 21), roughly 0..1
        self.register_buffer('coords', xy[None])
        layers, ch = [], 7
        for dil in (1, 2, 4, 8, 1):
            layers += [nn.Conv2d(ch, width, 3, padding=dil, dilation=dil), nn.BatchNorm2d(width),
                       nn.ReLU(inplace=True)]
            ch = width
        self.body = nn.Sequential(*layers)
        self.head = nn.Conv2d(width, 1, 1)

    def forward(self, x):
        known = x[:, 1:2]
        h = torch.clamp(x[:, :1], -HEIGHT_CLIP, HEIGHT_CLIP) * known
        slope, step = terrain_features(h)
        # worst of slope/step within ~0.5 m: what the robot's body (1.25 m wide) runs into
        body = F.max_pool2d(torch.maximum(slope, step) * known, 5, stride=1, padding=2)
        z = torch.cat([h, known, slope * known, step * known, body,
                       self.coords.expand(x.shape[0], -1, -1, -1)], 1)
        return self.head(self.body(z))[:, 0]


def terrain_features(h):
    """Slope (deg / 32) and step height (m / 0.15) maps, like costmap.rule_costmap."""
    p = F.pad(h, (1, 1, 1, 1), mode='replicate')
    gx = (p[:, :, 1:-1, 2:] - p[:, :, 1:-1, :-2]) / (2 * RES)
    gy = (p[:, :, 2:, 1:-1] - p[:, :, :-2, 1:-1]) / (2 * RES)
    slope = torch.atan(torch.sqrt(gx ** 2 + gy ** 2 + 1e-9)) * (180 / math.pi) / 32.0
    step = torch.stack([(h - p[:, :, 1:-1, 2:]).abs(), (h - p[:, :, 1:-1, :-2]).abs(),
                        (h - p[:, :, 2:, 1:-1]).abs(), (h - p[:, :, :-2, 1:-1]).abs()]).amax(0) / 0.15
    return slope, step


class Exported(nn.Module):
    """What goes into the ONNX file: same input, probabilities out."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        return torch.sigmoid(self.net(x))
