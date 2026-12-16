#!/usr/bin/env python3
"""
How JPEG-style DCT compression trades file size against image quality.

Plain-words idea
----------------
A photo is mostly smooth: neighbouring pixels usually look alike. JPEG
exploits that by chopping the image into 8x8 blocks and re-describing each
block not as 64 pixel values, but as 64 "wave strengths" (the Discrete
Cosine Transform, DCT). The first strength says "how bright is this block
overall"; the rest say "how much fine detail, in which direction". In a
smooth block almost all the energy sits in the first few strengths, so the
rest can be rounded coarsely -- or to zero -- and nobody notices.

This script measures that trade-off on two synthetic 256x256 grayscale
images: a smooth scene (gradient + shapes) and a noisy texture. For each
JPEG quality setting it reports how many coefficients survive quantization,
an entropy-based size estimate, and the PSNR (peak signal-to-noise ratio,
in decibels; higher = closer to the original, >40 dB is usually visually
transparent, <30 dB looks visibly degraded).

Run:  python3 dct_compression.py          (requires numpy)
"""

from __future__ import annotations

import math
from collections import Counter

import numpy as np

# Standard JPEG luminance quantization table (ITU T.81, Annex K).
# Small numbers top-left = "keep this detail accurately";
# large numbers bottom-right = "round this fine detail away".
BASE_QTABLE = np.array(
    [
        [16, 11, 10, 16, 24, 40, 51, 61],
        [12, 12, 14, 19, 26, 58, 60, 55],
        [14, 13, 16, 24, 40, 57, 69, 56],
        [14, 17, 22, 29, 51, 87, 80, 62],
        [18, 22, 37, 56, 68, 109, 103, 77],
        [24, 35, 55, 64, 81, 104, 113, 92],
        [49, 64, 78, 87, 103, 121, 120, 101],
        [72, 92, 95, 98, 112, 100, 103, 99],
    ],
    dtype=np.float64,
)


def dct_matrix(n: int = 8) -> np.ndarray:
    """Orthonormal DCT-II basis: D @ block @ D.T transforms a block."""
    d = np.empty((n, n))
    for k in range(n):
        scale = math.sqrt(1.0 / n) if k == 0 else math.sqrt(2.0 / n)
        for x in range(n):
            d[k, x] = scale * math.cos((2 * x + 1) * k * math.pi / (2 * n))
    return d


D = dct_matrix()


def scaled_qtable(quality: int) -> np.ndarray:
    """libjpeg quality scaling: quality 50 = the table as-is."""
    if quality <= 50:
        scale = 5000 // quality
    else:
        scale = 200 - 2 * quality
    return np.maximum(1, np.floor((BASE_QTABLE * scale + 50) / 100))


def blocks(image: np.ndarray):
    """Yield (row, col, 8x8 block) over an image whose sides divide by 8."""
    h, w = image.shape
    for r in range(0, h, 8):
        for c in range(0, w, 8):
            yield r, c, image[r : r + 8, c : c + 8]


def compress_roundtrip(image: np.ndarray, quality: int) -> dict:
    """Quantize every block's DCT, reconstruct, and measure the damage."""
    qtable = scaled_qtable(quality)
    rebuilt = np.empty_like(image)
    quantized_all = []

    for r, c, block in blocks(image):
        coeffs = D @ (block - 128.0) @ D.T          # level-shift, then DCT
        quantized = np.round(coeffs / qtable)        # the lossy step
        quantized_all.append(quantized.ravel())
        restored = D.T @ (quantized * qtable) @ D    # dequantize + inverse DCT
        rebuilt[r : r + 8, c : c + 8] = np.clip(restored + 128.0, 0, 255)

    flat = np.concatenate(quantized_all)
    nonzero = int(np.count_nonzero(flat))

    # Size estimate: Shannon entropy of the quantized coefficients.
    # Real JPEG (zigzag + run-length + Huffman) lands near this figure,
    # plus a small fixed header we ignore here.
    counts = Counter(flat.astype(int).tolist())
    total = flat.size
    entropy_bits = -sum(
        (n / total) * math.log2(n / total) for n in counts.values()
    ) * total

    mse = float(np.mean((image - rebuilt) ** 2))
    psnr = float("inf") if mse == 0 else 10 * math.log10(255.0**2 / mse)

    return {
        "quality": quality,
        "nonzero_pct": 100.0 * nonzero / total,
        "est_bytes": entropy_bits / 8,
        "psnr_db": psnr,
    }


def smooth_scene(size: int = 256) -> np.ndarray:
    """Gradient sky, a bright disc (sun), and a dark band (horizon)."""
    y, x = np.mgrid[0:size, 0:size].astype(np.float64)
    img = 60 + 120 * (y / size) + 30 * np.sin(x / 40.0)
    img[(x - 170) ** 2 + (y - 70) ** 2 < 45**2] = 235        # sun
    img[y > 200] = 45 + 20 * np.sin(x[y > 200] / 9.0)        # ground detail
    return np.clip(img, 0, 255)


def noisy_texture(size: int = 256, seed: int = 42) -> np.ndarray:
    """Same scene buried in per-pixel noise: DCT's worst case."""
    rng = np.random.default_rng(seed)
    return np.clip(smooth_scene(size) + rng.normal(0, 25, (size, size)), 0, 255)


def report(name: str, image: np.ndarray) -> None:
    raw = image.size  # 1 byte per grayscale pixel
    print(f"\n{name}  (raw: {raw:,} bytes)")
    print(f"{'quality':>8} {'coeffs kept':>12} {'est. size':>12} "
          f"{'ratio':>8} {'PSNR':>9}")
    for quality in (95, 90, 75, 50, 25, 10):
        r = compress_roundtrip(image, quality)
        print(f"{quality:>8} {r['nonzero_pct']:>11.2f}% "
              f"{r['est_bytes']:>10,.0f} B {raw / r['est_bytes']:>7.1f}x "
              f"{r['psnr_db']:>7.2f} dB")


if __name__ == "__main__":
    report("Smooth scene (what DCT is built for)", smooth_scene())
    report("Noisy texture (DCT's worst case)", noisy_texture())
    print("\nReading guide: PSNR > 40 dB ~ visually transparent, "
          "30-40 dB mild loss, < 30 dB visibly degraded.")
