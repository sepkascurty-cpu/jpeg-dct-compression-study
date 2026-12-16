# JPEG & the DCT: How Throwing Away Detail Shrinks a Photo 12×

![Domain](https://img.shields.io/badge/domain-signal_processing_%2B_applied_math-blue)
![Type](https://img.shields.io/badge/type-mini--research-green)
![Code](https://img.shields.io/badge/code-python_%2B_numpy-yellow)
![Lossy](https://img.shields.io/badge/compression-lossy-orange)

## TL;DR

A photo is mostly smooth — neighbouring pixels usually look alike. JPEG
exploits that: it chops the image into 8×8 blocks and re-describes each block
as 64 "wave strengths" instead of 64 pixel values (the **Discrete Cosine
Transform**, DCT). In a smooth block almost all the energy piles into the
first few strengths, so the rest can be rounded coarsely, or to zero, and
nobody notices. In the simulation in this repo, a smooth 256×256 grayscale
scene compresses from **65,536 bytes to an estimated 5,292 bytes (12.4×)**
at quality 75 while staying visually near-transparent (**PSNR 43.06 dB**),
keeping only **6.32%** of its coefficients. The same pipeline on a noisy
image manages just **2.8×** at visibly degraded quality — DCT compression
only works when the image cooperates.

![Pipeline diagram](architecture.svg)

## The question

> How much of an image can we throw away before anyone notices — and what
> property of the image decides how much we can throw away?

## Background, in plain words

Imagine describing a hillside. You could list the height at every single
step — accurate, but a very long list. Or you could say "it rises gently,
with one big bump near the middle and a little roughness on top." That
second description is short because it separates the *broad shape* from the
*fine detail*, and you can be sloppy about the fine detail without changing
what the hillside looks like.

That is exactly what the DCT does to each 8×8 block of pixels. It rewrites
64 pixel brightnesses as 64 coefficients, each answering: "how much of this
particular wave pattern is in the block?" The first coefficient (the **DC**
term) is the block's average brightness — the broad shape. Coefficients
further from the corner describe faster and faster ripples across the block
— the fine detail. Human eyes are far more sensitive to broad shape than to
fine ripples, especially in brightness patterns that alternate every pixel.
JPEG's whole trick is to spend its bits where eyes look, and starve the rest.

Technically: the 2D DCT-II of a level-shifted block `B` is
`F = D · B · Dᵀ`, where `D` is the orthonormal cosine basis matrix built in
[`dct_compression.py`](dct_compression.py). Because `D` is orthonormal, the
transform itself is lossless and energy-preserving (Parseval's theorem) —
all the loss happens in the next step.

## How it works, component by component

| Stage | Plain-words job | What actually happens |
|---|---|---|
| **Block split** | Cut the photo into postage stamps | Image → independent 8×8 blocks (1,024 blocks for 256×256) |
| **Level shift** | Centre the values on zero | Subtract 128 from every pixel |
| **DCT** | Separate broad shape from fine ripples | `F = D · B · Dᵀ` per block; energy compacts into the top-left corner |
| **Quantization** | Round the ripples away — *the only lossy step* | Divide each coefficient by a table entry and round; fine-detail entries are large, so small ripples become exactly 0 |
| **Entropy coding** | Write down what's left, compactly | Zigzag scan (broad → fine), run-length encode the zeros, Huffman-code the rest |

The **quantization table** is where the quality knob lives. The standard
JPEG luminance table (ITU T.81, Annex K) has small divisors near the DC
corner ("keep this accurately") growing to ~100 in the far corner ("round
this away"). A quality setting scales the whole table: quality 50 uses it
as-is, quality 90 divides by roughly one fifth as much, quality 10 by five
times as much (the libjpeg scaling rule, implemented in `scaled_qtable`).

Decoding runs the pipeline backwards: dequantize (multiply back — the
rounded-away detail does **not** come back), inverse DCT, add 128.

## Method

[`dct_compression.py`](dct_compression.py) implements the pipeline above
with NumPy on two synthetic 256×256 grayscale images:

1. **Smooth scene** — gradient sky, a bright disc, a textured ground band.
   This is what DCT is built for.
2. **Noisy texture** — the same scene plus per-pixel Gaussian noise
   (σ = 25). Noise is pure fine detail, so it is DCT's worst case.

For qualities 95, 90, 75, 50, 25 and 10 it measures:

- **Coefficients kept** — percentage of quantized coefficients that are
  non-zero (the rest cost almost nothing after run-length coding).
- **Estimated size** — Shannon entropy of the quantized coefficients, in
  bytes. Real JPEG (zigzag + RLE + Huffman) lands near this figure, plus a
  small fixed header this estimate ignores.
- **PSNR** — peak signal-to-noise ratio in decibels. Rule of thumb:
  > 40 dB visually transparent, 30–40 dB mild loss, < 30 dB visibly degraded.

## Findings

### Smooth scene (raw: 65,536 bytes)

| Quality | Coefficients kept | Est. size | Ratio | PSNR |
|---:|---:|---:|---:|---:|
| 95 | 9.63% | 8,414 B | 7.8× | 56.40 dB |
| 90 | 7.62% | 6,818 B | 9.6× | 50.75 dB |
| 75 | 6.32% | 5,292 B | 12.4× | 43.06 dB |
| 50 | 5.26% | 4,295 B | 15.3× | 38.94 dB |
| 25 | 3.38% | 2,991 B | 21.9× | 35.78 dB |
| 10 | 2.34% | 2,037 B | 32.2× | 32.46 dB |

### Noisy texture (raw: 65,536 bytes)

| Quality | Coefficients kept | Est. size | Ratio | PSNR |
|---:|---:|---:|---:|---:|
| 95 | 90.74% | 42,377 B | 1.5× | 42.48 dB |
| 90 | 81.69% | 34,075 B | 1.9× | 36.48 dB |
| 75 | 58.05% | 23,304 B | 2.8× | 28.56 dB |
| 50 | 35.26% | 15,717 B | 4.2× | 23.98 dB |
| 25 | 18.29% | 9,264 B | 7.1× | 21.88 dB |
| 10 | 5.52% | 3,731 B | 17.6× | 20.64 dB |

Three things stand out:

1. **Energy compaction is real.** Even at quality 95, over 90% of the smooth
   scene's coefficients quantize to zero. The DCT didn't compress anything by
   itself — it *rearranged* the information so that most of it became
   disposable.
2. **The quality curve has a knee.** Going from quality 75 → 50 on the smooth
   scene saves only ~1 KB more (5,292 → 4,295 B) but drops PSNR below the
   40 dB transparency line. Going 90 → 75 saves ~1.5 KB and stays
   transparent. That knee is why quality ~75–85 is the usual web default.
3. **Noise defeats the trick.** The noisy image keeps 58% of its coefficients
   at quality 75 and still degrades to 28.56 dB, because noise *is* fine
   detail spread over every coefficient. There is nothing to compact. This is
   also why high-ISO photos produce surprisingly large JPEGs, and why
   denoising before saving shrinks files so effectively.

## Try it

```bash
pip install numpy
python3 dct_compression.py
```

```python
from dct_compression import smooth_scene, compress_roundtrip

result = compress_roundtrip(smooth_scene(), quality=75)
# {'quality': 75, 'nonzero_pct': 6.32, 'est_bytes': 5292.0, 'psnr_db': 43.06}
```

## Best practices (what this means in real systems)

- **Quality 75–85 is the sweet spot** for photographic content on the web:
  past the knee, extra bits buy decibels nobody can see.
- **Never re-save a JPEG repeatedly.** Each round re-quantizes already-rounded
  coefficients; error compounds and 8×8 block boundaries ("blocking
  artifacts") creep in. Edit from the original, export once.
- **Denoise and downscale before compressing.** Both remove fine detail the
  DCT would otherwise spend bits preserving.
- **Don't use JPEG for text, line art, or screenshots.** Sharp edges are
  broadband — they need every coefficient — so they ring and smear. PNG or
  WebP-lossless handle them far better.
- **Chroma subsampling is the same trick, second act:** real JPEG also stores
  colour at half or quarter resolution, because eyes resolve brightness
  detail far better than colour detail. (This study is grayscale-only.)

## Troubleshooting

| Symptom | Likely cause |
|---|---|
| File barely shrinks | Noisy or highly detailed source — nothing to compact (see findings #3) |
| Visible square blocks | Quality too low; neighbouring blocks' DC terms no longer agree |
| Halos around text/edges | Ringing from truncated high frequencies — use a lossless format |
| Image gets worse every save | Generational loss from repeated re-quantization |

## Limitations

- Grayscale only: no colour conversion (YCbCr) or chroma subsampling, which
  contribute a large share of real JPEG's savings.
- Size is an entropy estimate, not a real Huffman-coded bitstream; a true
  JPEG file adds headers, quantization/Huffman tables, and restart markers.
- Synthetic images, one seed: real photographs sit between the two extremes
  measured here, usually closer to the smooth scene.
- PSNR is a crude proxy for perceived quality; it weights all pixel error
  equally, while eyes do not. (SSIM and perceptual metrics exist for this.)

## References

- ITU-T Recommendation T.81, *Digital compression and coding of
  continuous-tone still images* (the JPEG standard), 1992.
- Wallace, G. K., "The JPEG Still Picture Compression Standard",
  *Communications of the ACM*, 34(4), 1991.
- Ahmed, N., Natarajan, T., Rao, K. R., "Discrete Cosine Transform",
  *IEEE Transactions on Computers*, C-23(1), 1974.
- Pennebaker, W. B., Mitchell, J. L., *JPEG: Still Image Data Compression
  Standard*, Van Nostrand Reinhold, 1993.
