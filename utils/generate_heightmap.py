"""
Standalone utility: generates a synthetic 8-bit RAW heightmap file
using multi-octave Perlin-style noise via NumPy.

Usage
-----
  python utils/generate_heightmap.py [output.raw] [size]

  output.raw  – path to write (default: heightmap.raw)
  size        – square grid resolution (default: 256)

The file is a flat array of ``size * size`` bytes (uint8, row-major).
"""

import os
import sys
import math
import numpy as np


def _smooth_noise(w: int, h: int, scale: float) -> np.ndarray:
    """Generate a single noise octave by upsampling a small random grid."""
    small_w = max(2, int(w / scale))
    small_h = max(2, int(h / scale))
    small   = np.random.rand(small_h, small_w).astype(np.float32)

    # Bicubic-style upsampling via repeated linear interp
    x_src = np.linspace(0, small_w - 1, w)
    y_src = np.linspace(0, small_h - 1, h)

    xi = x_src.astype(int)
    yi = y_src.astype(int)
    xf = x_src - xi
    yf = y_src - yi

    xi = np.clip(xi, 0, small_w - 2)
    yi = np.clip(yi, 0, small_h - 2)

    # Bilinear interpolation
    xf2d, yf2d = np.meshgrid(xf, yf)
    xi2d, yi2d = np.meshgrid(xi, yi)

    v00 = small[yi2d,     xi2d    ]
    v10 = small[yi2d,     xi2d + 1]
    v01 = small[yi2d + 1, xi2d    ]
    v11 = small[yi2d + 1, xi2d + 1]

    result = (v00 * (1 - xf2d) * (1 - yf2d) +
              v10 *      xf2d  * (1 - yf2d) +
              v01 * (1 - xf2d) *      yf2d  +
              v11 *      xf2d  *      yf2d )
    return result


def generate(size: int = 256, seed: int = 42) -> np.ndarray:
    """Return a (size, size) uint8 heightmap array."""
    np.random.seed(seed)
    hmap = np.zeros((size, size), dtype=np.float32)

    # Octaves: amplitude, scale
    octaves = [
        (1.0,   size / 2),
        (0.5,   size / 4),
        (0.25,  size / 8),
        (0.125, size / 16),
    ]
    total_amp = sum(a for a, _ in octaves)

    for amp, scale in octaves:
        hmap += amp * _smooth_noise(size, size, scale)

    hmap /= total_amp

    # Add a gentle radial falloff so edges are low (island effect)
    cx, cy = size / 2, size / 2
    y_idx, x_idx = np.indices((size, size))
    dist = np.sqrt((x_idx - cx)**2 + (y_idx - cy)**2) / (size * 0.5)
    falloff = np.clip(1.0 - dist * 0.9, 0, 1) ** 2
    hmap *= falloff

    # Normalise to full 8-bit range
    hmap = (hmap - hmap.min()) / (hmap.max() - hmap.min() + 1e-8)
    return (hmap * 255).astype(np.uint8)


def main():
    out_path = sys.argv[1] if len(sys.argv) > 1 else "heightmap.raw"
    size     = int(sys.argv[2]) if len(sys.argv) > 2 else 256

    hmap = generate(size)
    hmap.tofile(out_path)
    print(f"Heightmap written: {out_path}  ({size}×{size} pixels, "
          f"{hmap.nbytes} bytes)")

    # Optionally also save a PNG preview
    try:
        import cv2 # type: ignore
        png_path = os.path.splitext(out_path)[0] + ".png"
        if png_path != out_path:      # never overwrite the RAW output
            cv2.imwrite(png_path, hmap)
            print(f"Preview PNG:       {png_path}")
    except Exception:
        pass


if __name__ == "__main__":
    main()
