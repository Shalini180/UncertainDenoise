"""Handcrafted uncertainty: a re-implementation of the six-component model of
Shalini & Joshua, IEEE Access 13 (2025), doi:10.1109/ACCESS.2025.3640164, Section III-C.

All components are computed from the NOISY input only, as in the paper. Grayscale images have no
colour channels, so U5 (chromatic coherence) is only computed for RGB input. Details the paper
leaves open (window sizes, smoothing, thresholds) are fixed here and listed in COMPONENT_NOTES so
the report can state them.

A single uncertainty map is obtained with a learned combiner (features -> predicted log |error|),
fitted on validation images only. That mirrors the paper, where a learned ensemble consumes the
uncertainty vector, and it gives the handcrafted features the same supervision as a learned head.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from skimage.feature import local_binary_pattern
from skimage.filters import prewitt, scharr, sobel

from . import classical

COMPONENTS = ("U1_spatial", "U2_structural", "U3_disagreement", "U4_spectral", "U6_texture")
COMPONENT_NOTES = {
    "U1_spatial": "log(1 + local variance), 7x7 window, variance in (0-255 scale)^2",
    "U2_structural": "1 - tanh(|grad| / 0.1); grad = mean of Sobel, Scharr, Prewitt magnitudes "
    "on a Gaussian(sigma=1) pre-smoothed image",
    "U3_disagreement": "pixel std of {bilateral, NLM, consensus = median of (gaussian, "
    "bilateral, NLM)}, divided by its image maximum",
    "U4_spectral": "local energy of (x - G_1.25 x) over local energy of (G_1.25 x - G_8 x), 9x9 "
    "windows; sigma 1.25 puts the Gaussian's half-power point near 0.3*pi",
    "U5_chromatic": "1 - min pairwise local (5x5) correlation of R, G, B; RGB only (not used for "
    "grayscale experiments)",
    "U6_texture": "|LBP variance - tau| / range, LBP(P=8, R=1, 'var'); tau = image median, range = "
    "1st-99th percentile spread; smoothed 7x7",
}


def _local_mean(a: np.ndarray, size: int) -> np.ndarray:
    return ndi.uniform_filter(a, size=size, mode="reflect")


def u1_spatial(x: np.ndarray, win: int = 7) -> np.ndarray:
    m = _local_mean(x, win)
    var = np.maximum(_local_mean(x * x, win) - m * m, 0.0)
    return np.log1p(var * 255.0**2)


def u2_structural(x: np.ndarray, theta: float = 0.1) -> np.ndarray:
    xs = ndi.gaussian_filter(x, 1.0)
    grad = (sobel(xs) + scharr(xs) + prewitt(xs)) / 3.0
    return 1.0 - np.tanh(grad / theta)


def u3_disagreement(x: np.ndarray, outputs: dict[str, np.ndarray] | None = None) -> np.ndarray:
    o = outputs or classical.all_classical(x)
    sd = np.std(np.stack([o["bilateral"], o["nlm"], o["consensus"]]), axis=0)
    return sd / max(float(sd.max()), 1e-8)


def u4_spectral(x: np.ndarray, win: int = 9) -> np.ndarray:
    g1 = ndi.gaussian_filter(x, 1.25)
    high = x - g1
    low = g1 - ndi.gaussian_filter(x, 8.0)
    return _local_mean(high * high, win) / (_local_mean(low * low, win) + 1e-6)


def u5_chromatic(rgb: np.ndarray, win: int = 5) -> np.ndarray:
    def corr(a, b):
        ma, mb = _local_mean(a, win), _local_mean(b, win)
        cov = _local_mean(a * b, win) - ma * mb
        va = np.maximum(_local_mean(a * a, win) - ma * ma, 1e-8)
        vb = np.maximum(_local_mean(b * b, win) - mb * mb, 1e-8)
        return cov / np.sqrt(va * vb)

    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    return 1.0 - np.minimum(np.minimum(corr(r, g), corr(g, b)), corr(r, b))


def u6_texture(x: np.ndarray, win: int = 7) -> np.ndarray:
    u8 = np.clip(np.round(x * 255), 0, 255).astype(np.uint8)
    lbp = np.nan_to_num(local_binary_pattern(u8, P=8, R=1, method="var"))
    tau = float(np.median(lbp))
    rng = float(np.percentile(lbp, 99) - np.percentile(lbp, 1)) or 1.0
    return _local_mean(np.abs(lbp - tau) / rng, win)


def components(x: np.ndarray, classical_outputs: dict | None = None) -> dict[str, np.ndarray]:
    """All grayscale components for one noisy image, as float32 maps of the image's shape."""
    out = {
        "U1_spatial": u1_spatial(x),
        "U2_structural": u2_structural(x),
        "U3_disagreement": u3_disagreement(x, classical_outputs),
        "U4_spectral": u4_spectral(x),
        "U6_texture": u6_texture(x),
    }
    return {k: v.astype(np.float32) for k, v in out.items()}


def feature_stack(comps: dict[str, np.ndarray]) -> np.ndarray:
    """(H*W, n_features). log1p on the heavy-tailed spectral ratio keeps the regressor stable."""
    cols = []
    for k in COMPONENTS:
        v = comps[k]
        cols.append(np.log1p(v) if k == "U4_spectral" else v)
    return np.stack([c.ravel() for c in cols], axis=1)


class Combiner:
    """Gradient-boosted regressor: handcrafted features -> log(|error| + eps) of a denoiser."""

    eps = 1e-3

    def __init__(self, max_iter: int = 200, seed: int = 0):
        from sklearn.ensemble import HistGradientBoostingRegressor

        self.model = HistGradientBoostingRegressor(
            max_iter=max_iter, learning_rate=0.1, max_leaf_nodes=31, random_state=seed
        )

    def fit(
        self,
        feats: list[np.ndarray],
        abs_errors: list[np.ndarray],
        n_per_image: int = 20000,
        seed: int = 0,
    ) -> Combiner:
        rng = np.random.default_rng(seed)
        X, y = [], []
        for f, e in zip(feats, abs_errors, strict=True):
            idx = rng.choice(len(f), size=min(n_per_image, len(f)), replace=False)
            X.append(f[idx])
            y.append(np.log(e.ravel()[idx] + self.eps))
        self.model.fit(np.concatenate(X), np.concatenate(y))
        return self

    # For Gaussian error e = sigma * z: E[log|z|] = -(euler_gamma + ln 2) / 2, so
    # exp(E[log|e|]) = 0.530 * sigma. Dividing by 0.530 turns the regressor's output into a std.
    LOG_ABS_TO_STD = float(np.exp((np.euler_gamma + np.log(2.0)) / 2.0))

    def predict_std_map(self, feats: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
        """Predicted error std map (image units), for calibration against the true error."""
        return (
            (np.exp(self.model.predict(feats)) * self.LOG_ABS_TO_STD)
            .reshape(shape)
            .astype(np.float32)
        )

    def predict_map(self, feats: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
        """Predicted typical |error| (geometric mean) map, same units as the image."""
        return (
            (np.exp(self.model.predict(feats)) - self.eps)
            .clip(min=0)
            .reshape(shape)
            .astype(np.float32)
        )

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self.model, f)

    @classmethod
    def load(cls, path: str | Path) -> Combiner:
        obj = cls.__new__(cls)
        with open(path, "rb") as f:
            obj.model = pickle.load(f)
        return obj
