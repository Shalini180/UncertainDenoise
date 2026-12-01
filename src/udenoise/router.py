"""Gain router: predict WHERE the heavy model helps, instead of where the light model is unsure.

Uncertainty answers "where is the light model wrong?"; routing needs "where would the heavy model
be right when the light one is not?". The first run showed the two coincide in the training noise
range and come apart under a noise shift. This module learns the second quantity directly.

Target, per 32x32 patch p:   gain(p) = mean_p[(light - clean)^2] - mean_p[(heavy - clean)^2]
Inputs (all available at inference, after the light model ran): the noisy image, the light
output and, optionally, the light model's predicted log-variance (`use_uncertainty`), which
tests whether learned uncertainty is a useful INPUT to routing even if it is a poor router alone.

Loss: Huber on the patch gain (scaled to 0-255^2 / 100 units) + a pairwise logistic ranking
loss between patches of the same crop, since routing only needs the ORDER of patches.
Trained on Train400 training crops with sigma in the same range as the denoisers (0-55);
validation uses held-out Train400 images at sigma 25 and 50 only (sigma 70 stays unseen).
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .config import resolve, save_config
from .data import list_images, noisy_test_pairs, train_val_split
from .infer import predict
from .models import get_device, load_model
from .routing import route_curve
from .torch_data import PatchDataset

GAIN_SCALE = 255.0**2 / 100.0
LOGVAR_CENTER, LOGVAR_SCALE = -7.0, 2.0


class GainRouter(nn.Module):
    def __init__(self, use_uncertainty: bool = True, width: int = 16, depth: int = 5):
        super().__init__()
        in_ch = 3 if use_uncertainty else 2
        layers: list[nn.Module] = [nn.Conv2d(in_ch, width, 3, padding=1), nn.ReLU(inplace=True)]
        for _ in range(depth - 2):
            layers += [nn.Conv2d(width, width, 3, padding=2, dilation=2), nn.ReLU(inplace=True)]
        layers.append(nn.Conv2d(width, 1, 3, padding=1))
        self.net = nn.Sequential(*layers)
        self.use_uncertainty = use_uncertainty
        self.hparams = {"use_uncertainty": use_uncertainty, "width": width, "depth": depth}

    def forward(self, noisy, light_mean, light_logvar=None):
        x = [noisy, light_mean]
        if self.use_uncertainty:
            x.append((light_logvar - LOGVAR_CENTER) / LOGVAR_SCALE)
        return self.net(torch.cat(x, dim=1))

    def flops_per_pixel(self) -> int:
        return sum(
            2 * m.in_channels * m.out_channels * 9
            for m in self.modules()
            if isinstance(m, nn.Conv2d)
        )


def save_router(model: GainRouter, path, **extra) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "hparams": model.hparams, **extra}, path)


def load_router(path, device="cpu") -> GainRouter:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    m = GainRouter(**ckpt["hparams"])
    m.load_state_dict(ckpt["state_dict"])
    return m.to(device).eval()


@torch.no_grad()
def predict_gain(
    router: GainRouter, noisy: np.ndarray, light_mean: np.ndarray, light_var: np.ndarray, device
) -> np.ndarray:
    """Per-pixel predicted gain map (higher = route to the heavy model)."""

    def t(a):
        return torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32))[None, None].to(device)

    logvar = np.log(np.maximum(light_var, 1e-12))
    return router(t(noisy), t(light_mean), t(logvar))[0, 0].float().cpu().numpy()


def patch_pool(x: torch.Tensor, p: int) -> torch.Tensor:
    return F.avg_pool2d(x, p, p)


def pairwise_rank_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """pred/target: (B, n) patch scores of the same crop. Logistic loss on every ordered pair,
    weighted by how different the two true gains are (near-ties barely count)."""
    dp = pred[:, :, None] - pred[:, None, :]
    dt = target[:, :, None] - target[:, None, :]
    w = dt.abs()
    sign = torch.sign(dt)
    return (w * F.softplus(-sign * dp)).sum() / w.sum().clamp_min(1e-8)


def routing_share(
    router, light, heavy, files, device, sigmas=(25, 50), p: int = 32, budget: float = 0.25
) -> float:
    """Mean share of the oracle's gain captured at `budget` on validation images."""
    shares = []
    fr = np.array([0.0, budget])
    for s in sigmas:
        for _, clean, noisy in noisy_test_pairs(files, s, seed=4242):
            lm, lv = predict(light, noisy, device)
            hm, _ = predict(heavy, noisy, device)
            g = predict_gain(router, noisy, lm, lv, device)
            r = route_curve(clean, lm, hm, g, p, fr)
            o = route_curve(clean, lm, hm, None, p, fr, mode="oracle")
            if o[1] - o[0] > 1e-6:
                shares.append((r[1] - r[0]) / (o[1] - o[0]))
    return float(np.mean(shares)) if shares else float("nan")


def train_router(cfg: dict, run_dir) -> dict:
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    save_config(cfg, run_dir / "config.yaml")
    rc, dc = cfg["router"], cfg["data"]
    torch.manual_seed(int(rc.get("seed", 0)))
    np.random.seed(int(rc.get("seed", 0)))
    device = get_device(rc.get("device", "auto"))
    light = load_model(resolve(cfg["eval"]["light_models"][0]), device)
    heavy = load_model(resolve(cfg["eval"]["heavy_model"]), device)
    for m in (light, heavy):
        for prm in m.parameters():
            prm.requires_grad = False

    files = list_images(resolve(dc["train_dir"]))
    train_files, val_files = train_val_split(files, int(dc["n_val"]), int(dc["split_seed"]))
    iters, bs, crop, p = int(rc["iters"]), int(rc["batch"]), int(rc["crop"]), int(rc["patch"])
    ds = PatchDataset(train_files, crop, tuple(rc.get("sigma_range", [0, 55])), length=iters * bs)
    loader = torch.utils.data.DataLoader(
        ds, batch_size=bs, num_workers=int(rc.get("num_workers", 0))
    )
    router = GainRouter(
        bool(rc.get("use_uncertainty", True)), int(rc.get("width", 16)), int(rc.get("depth", 5))
    ).to(device)
    opt = torch.optim.Adam(router.parameters(), lr=float(rc.get("lr", 1e-3)))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: 0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(s, iters) / iters))
    )
    lam = float(rc.get("rank_weight", 1.0))
    log = open(run_dir / "log.jsonl", "a")
    best, t0, run = -1.0, time.time(), []
    print(
        f"{run_dir.name}: router {sum(q.numel() for q in router.parameters()):,} params, "
        f"{router.flops_per_pixel():,} FLOPs/pixel, uncertainty input: {router.use_uncertainty}, "
        f"{iters} iters on {device}"
    )
    for step, (noisy, clean, _) in enumerate(loader, start=1):
        noisy, clean = noisy.to(device), clean.to(device)
        with torch.no_grad():
            lm, llv = light(noisy)
            hm, _ = heavy(noisy)
            gain = ((lm - clean) ** 2 - (hm - clean) ** 2) * GAIN_SCALE
            target = patch_pool(gain, p).flatten(1)
        pred = patch_pool(router(noisy, lm, llv), p).flatten(1)
        loss = F.smooth_l1_loss(pred, target) + lam * pairwise_rank_loss(pred, target)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        run.append(float(loss.detach()))
        if step % int(rc.get("val_every", 500)) == 0 or step == iters:
            router.eval()
            share = routing_share(router, light, heavy, val_files, device, p=p)
            router.train()
            rec = {
                "step": step,
                "loss": float(np.mean(run)),
                "val_share_of_oracle": share,
                "minutes": (time.time() - t0) / 60,
            }
            run = []
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(
                f"step {step:5d} | loss {rec['loss']:.4f} | val share of oracle gain at 25% "
                f"{share:.3f} | {rec['minutes']:.1f} min"
            )
            if share > best:
                best = share
                save_router(router, run_dir / "best.pt", step=step, val_share=share)
        if step >= iters:
            break
    log.close()
    summary = {
        "best_val_share": best,
        "flops_per_pixel": router.flops_per_pixel(),
        "use_uncertainty": router.use_uncertainty,
        "minutes": (time.time() - t0) / 60,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary
