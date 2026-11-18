#!/usr/bin/env python3
"""Generate a varied-terrain heightmap PNG for Gazebo.

The map has a flat spawn area in the middle and a different kind of terrain in
each direction, so you can drive to easy and hard ground on purpose:

    +x (east)   ramp up to a plateau with steep cliff edges
    +y (north)  a big steep hill
    -x (west)   boulder field (many small bumps)
    -y (south)  a 1 m deep trench running east-west
    everywhere  gentle rolling noise on top

Gazebo heightmap rules:
  - image must be square, with side length 2^n + 1 (we use 257)
  - grayscale: black = lowest point, white = highest point
The real-world size and height range are set in the world SDF (<size>).
Here we work in metres relative to the flat spawn area (z = 0 here) and convert
at the end: pixel 0..1 -> Z_MIN..Z_MAX. In the world, pixel 0 is at z = 0, so
the spawn area ends up at z = -Z_MIN = 1 m.

Usage:
  python3 make_heightmap.py [output.png] [seed]
"""
import os
import sys

import numpy as np
from PIL import Image

SIZE = 257            # pixels per side (2^8 + 1)
WORLD_M = 60.0        # must match <size> x/y in the world SDF
Z_MIN, Z_MAX = -1.0, 4.0  # heights (relative to spawn) for black/white. SDF <size> z = 5
FLAT_RADIUS_M = 6.0   # perfectly flat spawn area (z = 0) around the origin
BLEND_M = 6.0         # distance over which flat blends into the terrain


def value_noise(size, cells, rng):
    """Smooth random field: random grid values, bicubic-upscaled to `size`."""
    grid = rng.random((cells + 1, cells + 1)).astype(np.float32)
    img = Image.fromarray(grid, mode='F').resize((size, size), Image.BICUBIC)
    return np.asarray(img)


def smoothstep(edge0, edge1, x):
    """0 below edge0, 1 above edge1, smooth S-curve in between."""
    t = np.clip((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def build_height(rng):
    """Return a SIZE x SIZE array of terrain heights in metres."""
    coords = (np.arange(SIZE) / (SIZE - 1) - 0.5) * WORLD_M
    # Image row 0 is the +y edge of the world, so flip y for the rows
    xx, yy = np.meshgrid(coords, coords[::-1])

    # Gentle rolling ground everywhere (about 0..0.8 m)
    z = np.zeros((SIZE, SIZE), dtype=np.float32)
    for cells, amp in [(6, 0.5), (16, 0.2), (60, 0.08)]:
        z += amp * value_noise(SIZE, cells, rng)

    # East: 8 m long ramp up to a 2.5 m plateau (~17 deg slope). The plateau is
    # 12 m wide in y and drops off with ~1.5 m wide, near-vertical cliffs.
    ramp = smoothstep(11, 19, xx)
    width = 1.0 - smoothstep(6, 7.5, np.abs(yy))
    z += 2.5 * ramp * width

    # North: a steep round hill, 3.5 m tall, centred 20 m out (~25 deg sides)
    r = np.hypot(xx, yy - 20)
    z += 3.5 * (1.0 - smoothstep(0, 8, r))

    # West: boulder field, random rounded bumps 0.3..0.9 m tall
    for _ in range(60):
        bx, by = rng.uniform(-27, -11), rng.uniform(-9, 9)
        radius, h = rng.uniform(0.5, 1.2), rng.uniform(0.3, 0.9)
        z += h * np.exp(-((xx - bx) ** 2 + (yy - by) ** 2) / (2 * (radius / 2) ** 2))

    # South: trench along x at y = -15, 2.5 m wide at the bottom, 1 m deep
    across = np.abs(yy + 15)
    along = 1.0 - smoothstep(18, 20, np.abs(xx))
    z -= 1.0 * (1.0 - smoothstep(1.25, 2.0, across)) * along

    # Flat spawn area: blend everything down to exactly z = 0 near the origin
    z *= smoothstep(FLAT_RADIUS_M, FLAT_RADIUS_M + BLEND_M, np.hypot(xx, yy))
    return np.clip(z, Z_MIN, Z_MAX)


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else 'heightmap.png'
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 42
    rng = np.random.default_rng(seed)

    z = build_height(rng)
    pixels = (z - Z_MIN) / (Z_MAX - Z_MIN)
    Image.fromarray((pixels * 65535).astype(np.uint16)).save(out)
    print(f'wrote {out} ({SIZE}x{SIZE}, 16-bit, seed {seed}), '
          f'heights {z.min():.2f}..{z.max():.2f} m')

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
