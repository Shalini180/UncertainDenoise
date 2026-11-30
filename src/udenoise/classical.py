"""Classical denoisers: baselines, and the 'algorithmic disagreement' component U3.

These are the same three families as the prior paper (bilateral, non-local means, a consensus),
here through scikit-image. The noise level is estimated from the image (blind), so the baselines
get no oracle information that the CNNs do not get either.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from skimage.filters import gaussian
from skimage.restoration import denoise_bilateral, denoise_nl_means

_IMMERKAER = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float64)


def noise_sigma(img: np.ndarray) -> float:
    """Blind noise std estimate in [0, 1] units: Immerkaer, 'Fast noise variance estimation',
    CVIU 64(2), 1996. Image structure is largely cancelled by the Laplacian-difference mask."""
    r = np.abs(ndi.convolve(img.astype(np.float64), _IMMERKAER, mode="reflect"))[1:-1, 1:-1]
    return float(max(np.sqrt(np.pi / 2) * r.mean() / 6.0, 1e-4))


def gauss(img: np.ndarray, sigma: float | None = None) -> np.ndarray:
    s = noise_sigma(img) if sigma is None else sigma
    return gaussian(img, sigma=0.6 + 8.0 * s, preserve_range=True).astype(np.float32)


def bilateral(img: np.ndarray, sigma: float | None = None) -> np.ndarray:
    s = noise_sigma(img) if sigma is None else sigma
    x = np.clip(img, 0, 1)  # skimage's bilateral expects a non-negative range
    return denoise_bilateral(
        x, sigma_color=2.0 * s, sigma_spatial=1.5, win_size=7, channel_axis=None
    ).astype(np.float32)


def nlm(img: np.ndarray, sigma: float | None = None) -> np.ndarray:
    s = noise_sigma(img) if sigma is None else sigma
    return denoise_nl_means(
        img, h=0.8 * s, sigma=s, patch_size=5, patch_distance=6, fast_mode=True, channel_axis=None
    ).astype(np.float32)


def consensus(outputs: list[np.ndarray]) -> np.ndarray:
    """Pixel-wise median of several denoisers' outputs."""
    return np.median(np.stack(outputs), axis=0).astype(np.float32)


def all_classical(img: np.ndarray) -> dict[str, np.ndarray]:
    s = noise_sigma(img)
    out = {"gaussian": gauss(img, s), "bilateral": bilateral(img, s), "nlm": nlm(img, s)}
    out["consensus"] = consensus([out["gaussian"], out["bilateral"], out["nlm"]])
    return out
