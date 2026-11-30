"""Uncertainty-guided routing: spend the heavy network only where the light one is unsure.

The image is split into p x p patches. A routing signal ranks the patches; the top fraction f is
taken from the heavy model's output, the rest from the light model's. Sweeping f traces a
quality-vs-compute curve. The cost of computing the signal itself is charged too (an ensemble
of K light models costs K light passes; test-time augmentation costs 8), so 'free' signals such
as a learned variance head are compared fairly with expensive ones.

For measurement both models are run on the full image and composited, which equals running the
heavy model on the selected patches with enough context; the cost is counted analytically.
"""

from __future__ import annotations

import numpy as np

from .metrics import patch_means, psnr

DEFAULT_FRACTIONS = np.round(np.linspace(0, 1, 21), 3)


def conv_flops_per_pixel(
    depth: int, width: int, in_ch: int = 1, out_ch: int = 2, k: int = 3
) -> int:
    """Multiply-accumulates x2 per output pixel for a DnCNN-style stack of 3x3 convolutions."""
    macs = in_ch * width * k * k + (depth - 2) * width * width * k * k + width * out_ch * k * k
    return 2 * macs


def composite(light: np.ndarray, heavy: np.ndarray, mask_patches: np.ndarray, p: int) -> np.ndarray:
    out = light.copy()
    for i, j in zip(*np.nonzero(mask_patches), strict=True):
        out[i * p : (i + 1) * p, j * p : (j + 1) * p] = heavy[
            i * p : (i + 1) * p, j * p : (j + 1) * p
        ]
    return out


def route_curve(
    clean: np.ndarray,
    light: np.ndarray,
    heavy: np.ndarray,
    score: np.ndarray | None,
    p: int = 32,
    fractions=DEFAULT_FRACTIONS,
    mode: str = "score",
    seed: int = 0,
) -> np.ndarray:
    """PSNR at each routed fraction. mode: 'score' (top patches by `score`), 'random', 'oracle'
    (patches where the heavy model reduces squared error most: an upper bound)."""
    h, w = (clean.shape[0] // p) * p, (clean.shape[1] // p) * p
    c, lt, hv = clean[:h, :w], light[:h, :w], heavy[:h, :w]
    if mode == "oracle":
        s = patch_means((lt - c) ** 2 - (hv - c) ** 2, p)
    elif mode == "random":
        s = np.random.default_rng(seed).random((h // p, w // p))
    else:
        s = patch_means(score[:h, :w], p)
    order = np.argsort(-s.ravel(), kind="stable")
    n = order.size
    out = []
    for f in fractions:
        mask = np.zeros(n, dtype=bool)
        mask[order[: int(round(f * n))]] = True
        out.append(psnr(c, composite(lt, hv, mask.reshape(s.shape), p)))
    return np.asarray(out)
