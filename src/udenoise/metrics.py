"""Quality and uncertainty metrics.

Denoising: PSNR, SSIM (data range 1).
Uncertainty, all measured against the true error e = denoised - clean:
  * Spearman rank correlation between uncertainty and |e| (pixels and patches)
  * Sparsification curve: drop the most-uncertain fraction of pixels, RMSE of the rest; the
    oracle drops the largest true errors. AUSE = area between the two (Ilg et al., ECCV 2018),
    on RMSE normalised by the full-image RMSE, so it is comparable across images.
  * Calibration (only for uncertainties in error units: predicted std vs observed RMSE per bin),
    ENCE (Levi et al. 2022) and Gaussian NLL.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr
from skimage.metrics import structural_similarity

FRACTIONS = np.linspace(0.0, 0.99, 34)


def psnr(clean: np.ndarray, est: np.ndarray) -> float:
    mse = float(np.mean((clean.astype(np.float64) - est) ** 2))
    return float("inf") if mse == 0 else 10 * np.log10(1.0 / mse)


def ssim(clean: np.ndarray, est: np.ndarray) -> float:
    return float(structural_similarity(clean, np.clip(est, 0, 1), data_range=1.0))


def patch_means(a: np.ndarray, p: int) -> np.ndarray:
    """Mean over non-overlapping p x p patches (the ragged border is dropped)."""
    h, w = (a.shape[0] // p) * p, (a.shape[1] // p) * p
    return a[:h, :w].reshape(h // p, p, w // p, p).mean(axis=(1, 3))


def spearman(unc: np.ndarray, abs_err: np.ndarray, n: int = 200_000, seed: int = 0) -> float:
    u, e = unc.ravel(), abs_err.ravel()
    if len(u) > n:
        idx = np.random.default_rng(seed).choice(len(u), size=n, replace=False)
        u, e = u[idx], e[idx]
    if np.ptp(u) == 0:
        return 0.0
    return float(spearmanr(u, e).statistic)


def sparsification(unc: np.ndarray, err: np.ndarray, fractions=FRACTIONS) -> dict:
    """Curves of normalised RMSE after removing the top-uncertainty (and top-error) fractions."""
    sq = (err.ravel().astype(np.float64)) ** 2
    n = len(sq)
    full = np.sqrt(sq.mean()) or 1e-12
    # Ties in uncertainty are broken at random so a constant map gives the 'random' curve.
    rng = np.random.default_rng(0)
    order_u = np.lexsort((rng.random(n), -unc.ravel()))
    order_o = np.argsort(-sq, kind="stable")

    def curve(order):
        csum = np.cumsum(sq[order][::-1])[::-1]  # csum[i] = sum of sq over order[i:]
        vals = []
        for f in fractions:
            k = int(round(f * n))
            k = min(k, n - 1)
            vals.append(np.sqrt(csum[k] / (n - k)) / full)
        return np.asarray(vals)

    cu, co = curve(order_u), curve(order_o)
    return {
        "fractions": np.asarray(fractions),
        "model": cu,
        "oracle": co,
        "ause": float(np.trapezoid(cu - co, fractions)),
    }


def calibration_bins(pred_std: np.ndarray, err: np.ndarray, n_bins: int = 15) -> dict:
    """Equal-count bins of predicted std; observed RMSE per bin. ENCE = mean |RMV - RMSE| / RMV."""
    s, e = pred_std.ravel(), err.ravel()
    order = np.argsort(s)
    bins = np.array_split(order, n_bins)
    rmv = np.array([np.sqrt(np.mean(s[b] ** 2)) for b in bins])
    rmse = np.array([np.sqrt(np.mean(e[b] ** 2)) for b in bins])
    ence = float(np.mean(np.abs(rmv - rmse) / np.maximum(rmv, 1e-12)))
    return {"rmv": rmv, "rmse": rmse, "ence": ence}


def gaussian_nll(err: np.ndarray, pred_var: np.ndarray) -> float:
    v = np.maximum(pred_var, 1e-10)
    return float(np.mean(0.5 * (np.log(2 * np.pi * v) + err**2 / v)))


def uncertainty_report(
    unc: np.ndarray, err: np.ndarray, patch: int = 32, std_units: bool = False
) -> dict:
    """All uncertainty metrics for one image. std_units=True if `unc` is a predicted std."""
    out = {
        "spearman_px": spearman(unc, np.abs(err)),
        "spearman_patch": spearman(patch_means(unc, patch), np.sqrt(patch_means(err**2, patch))),
        "ause": sparsification(unc, err)["ause"],
    }
    if std_units:
        out["ence"] = calibration_bins(unc, err)["ence"]
        out["nll"] = gaussian_nll(err, unc**2)
    return out
