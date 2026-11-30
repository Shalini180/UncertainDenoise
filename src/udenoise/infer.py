"""Inference: denoised image + uncertainty maps (numpy in, numpy out).

aleatoric   the model's own predicted variance (one forward pass, free)
tta         variance of the 8 flip/rotation predictions (8 passes)
ensemble    variance of K independently trained models' predictions (K passes,
            Lakshminarayanan et al., NeurIPS 2017)
"""

from __future__ import annotations

import time

import numpy as np
import torch

from .data import dihedral, dihedral_inverse


def _sync(device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


@torch.no_grad()
def predict(model, img: np.ndarray, device) -> tuple[np.ndarray, np.ndarray]:
    """(mean, aleatoric variance), both (H, W) float32."""
    x = torch.from_numpy(np.ascontiguousarray(img, dtype=np.float32))[None, None].to(device)
    mean, logvar = model(x)
    return mean[0, 0].float().cpu().numpy(), torch.exp(logvar)[0, 0].float().cpu().numpy()


def predict_tta(model, img: np.ndarray, device) -> dict[str, np.ndarray]:
    means, vars_ = [], []
    for k in range(8):
        m, v = predict(model, np.ascontiguousarray(dihedral(img, k)), device)
        means.append(dihedral_inverse(m, k))
        vars_.append(dihedral_inverse(v, k))
    means = np.stack(means)
    return {"mean": means.mean(0), "aleatoric": np.stack(vars_).mean(0), "tta_var": means.var(0)}


def predict_ensemble(models, img: np.ndarray, device) -> dict[str, np.ndarray]:
    preds = [predict(m, img, device) for m in models]
    means = np.stack([p[0] for p in preds])
    return {
        "mean": means.mean(0),
        "aleatoric": np.stack([p[1] for p in preds]).mean(0),
        "epistemic": means.var(0),
        "member0_mean": preds[0][0],
        "member0_var": preds[0][1],
    }


def timed(fn, *args, device=None):
    """Run fn(*args) and return (result, seconds), syncing the GPU so the time is real."""
    if device is not None:
        _sync(device)
    t0 = time.perf_counter()
    out = fn(*args)
    if device is not None:
        _sync(device)
    return out, time.perf_counter() - t0
