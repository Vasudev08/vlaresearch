#!/usr/bin/env python3
"""Generate a rough-terrain heightmap PNG for Gazebo.

Gazebo heightmap rules:
  - image must be square, with side length 2^n + 1 (we use 257)
  - grayscale: black = lowest point, white = highest point
The real-world size and height are set in the world SDF (<size>), not here.

Usage:
  python3 make_heightmap.py [output.png] [seed]
"""
import os
import sys

import numpy as np
from PIL import Image

SIZE = 257            # pixels per side (2^8 + 1)
WORLD_M = 60.0        # must match <size> x/y in the world SDF
FLAT_RADIUS_M = 6.0   # perfectly flat spawn area around the origin
BLEND_M = 8.0         # distance over which flat blends into rough terrain


def value_noise(size, cells, rng):
    """Smooth random field: random grid values, bicubic-upscaled to `size`."""
    grid = rng.random((cells + 1, cells + 1)).astype(np.float32)
    img = Image.fromarray(grid, mode='F').resize((size, size), Image.BICUBIC)
    return np.asarray(img)


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else 'heightmap.png'
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 42
    rng = np.random.default_rng(seed)

    # Sum of octaves: big hills + medium bumps + small roughness
    height = np.zeros((SIZE, SIZE), dtype=np.float32)
    for cells, amp in [(4, 1.0), (10, 0.5), (30, 0.2), (80, 0.06)]:
        height += amp * value_noise(SIZE, cells, rng)
    height = (height - height.min()) / (height.max() - height.min())

    # Flatten the area around the world origin so the robot spawns on level ground
    coords = (np.arange(SIZE) / (SIZE - 1) - 0.5) * WORLD_M
    xx, yy = np.meshgrid(coords, coords)
    dist = np.hypot(xx, yy)
    t = np.clip((dist - FLAT_RADIUS_M) / BLEND_M, 0.0, 1.0)
    t = t * t * (3 - 2 * t)  # smoothstep
    height *= t

    Image.fromarray((height * 65535).astype(np.uint16)).save(out)
    print(f'wrote {out} ({SIZE}x{SIZE}, 16-bit, seed {seed})')

    # Gazebo's terrain renderer expects a diffuse (colour) texture and a
    # normal map. Without them it crashes while compiling its shader.
    out_dir = os.path.dirname(os.path.abspath(out))
    make_textures(out_dir, rng)


def make_textures(out_dir, rng, tex=256):
    """Write a noisy dirt/grass colour texture and a flat-ish normal map."""
    # Colour: brown-green base modulated by two noise scales
    n = 0.6 * value_noise(tex, 16, rng) + 0.4 * value_noise(tex, 64, rng)
    n = (n - n.min()) / (n.max() - n.min())
    dirt = np.array([110, 85, 55], dtype=np.float32)
    grass = np.array([70, 100, 45], dtype=np.float32)
    rgb = dirt + (grass - dirt) * n[..., None]
    Image.fromarray(rgb.astype(np.uint8)).save(
        os.path.join(out_dir, 'terrain_diffuse.png'))

    # Normal map: tangent-space normals from the small-scale noise gradient
    gy, gx = np.gradient(value_noise(tex, 64, rng))
    nrm = np.stack([-gx * 8, -gy * 8, np.ones_like(gx)], axis=-1)
    nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True)
    Image.fromarray(((nrm * 0.5 + 0.5) * 255).astype(np.uint8)).save(
        os.path.join(out_dir, 'terrain_normal.png'))
    print(f'wrote terrain_diffuse.png and terrain_normal.png in {out_dir}')


if __name__ == '__main__':
    main()
