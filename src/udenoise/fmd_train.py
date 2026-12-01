"""Train a denoiser with learned variance on FMD microscopy frames (Part 2).

Input: two channels, the mean of the frames acquired so far and the map 1/sqrt(frames per pixel)
(a microscope knows how long it imaged each region). Target: the independent reference (mean of
frames that are never acquired). Training crops mix uniformly imaged and partially re-imaged
images, so the denoiser has seen the inputs that adaptive re-imaging produces.
`count_range` sets which frame counts training ever shows: the "edge" model in configs/fmd.yaml
never sees single-frame images, mirroring Part 1's training-range experiment on real noise.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from . import fmd
from .config import resolve, save_config
from .data import dihedral
from .losses import denoise_loss
from .metrics import gaussian_nll
from .models import DnCNNU, get_device, save_model


def model_input(img: np.ndarray, counts_px: np.ndarray) -> np.ndarray:
    """(2, H, W) float32 network input."""
    return np.stack([img, fmd.count_input(counts_px)]).astype(np.float32)


@torch.no_grad()
def predict_fmd(model, img: np.ndarray, counts_px: np.ndarray, device):
    """(denoised mean, predicted error variance), both (H, W) float32."""
    x = torch.from_numpy(model_input(img, counts_px))[None].to(device)
    mean, logvar = model(x)
    return mean[0, 0].float().cpu().numpy(), torch.exp(logvar)[0, 0].float().cpu().numpy()


def load_fovs(fc: dict, pairs: list[tuple[str, str]]) -> list[fmd.FOV]:
    cache = resolve(fc["cache"])
    index = fmd.load_index(cache)
    return [
        fmd.FOV.load(cache, index, c, f, int(fc["n_ref"]), int(fc["patch"]), int(fc["seed"]))
        for c, f in pairs
    ]


def split_pairs(fc: dict, which: str) -> list[tuple[str, str]]:
    """'train' | 'val' | 'test' (seen microscopes) | 'shift' (unseen microscope, every FOV)."""
    index = fmd.load_index(resolve(fc["cache"]))
    held = [str(f) for f in fc["test_fovs"]] + [str(f) for f in fc["val_fovs"]]
    if which == "train":
        return fmd.select(index, fc["train_configs"], exclude_fovs=held)
    if which == "val":
        return fmd.select(index, fc["train_configs"], fovs=[str(f) for f in fc["val_fovs"]])
    if which == "test":
        return fmd.select(index, fc["train_configs"], fovs=[str(f) for f in fc["test_fovs"]])
    if which == "shift":
        return fmd.select(index, fc["shift_configs"])
    raise ValueError(which)


class FMDCrops(Dataset):
    """Random crops: (input (2, s, s), reference (1, s, s), reference variance (1, s, s))."""

    def __init__(self, fovs, size: int, patch: int, count_range, length: int, p_uniform=0.5):
        self.fovs, self.size, self.patch = fovs, size, patch
        self.count_range, self.length, self.p_uniform = tuple(count_range), length, p_uniform

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, i: int):
        rng = np.random.default_rng(int(torch.randint(0, 2**31 - 1, (1,))))
        f = self.fovs[int(rng.integers(len(self.fovs)))]
        img, counts, ref = fmd.training_crop(
            f, self.size, self.patch, self.count_range, rng, self.p_uniform
        )
        k = int(rng.integers(8))
        x = np.ascontiguousarray(dihedral(model_input(img, counts), k))
        y = np.ascontiguousarray(dihedral(ref, k))[None]
        return torch.from_numpy(x), torch.from_numpy(y)


def validate(model, fovs, device, counts=(1, 2, 4), patch: int = 32) -> dict:
    """Uniformly imaged validation FOVs: corrected PSNR and NLL at each frame count."""
    model.eval()
    out = {}
    for n in counts:
        ps, nl = [], []
        for f in fovs:
            acq = f.acquisition(patch=patch, start=n)
            mean, var = predict_fmd(model, acq.image(), acq.count_map(), device)
            ps.append(fmd.psnr_from_mse(f.corrected_mse(mean)))
            nl.append(gaussian_nll(mean - f.reference, var))
        out[f"val_psnr_n{n}"] = float(np.mean(ps))
        out[f"val_nll_n{n}"] = float(np.mean(nl))
    model.train()
    return out


def train_fmd(cfg: dict, run_dir: str | Path) -> dict:
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    save_config(cfg, run_dir / "config.yaml")
    fc, tc, mc = cfg["fmd"], cfg["fmd_train"], cfg["fmd_model"]
    torch.manual_seed(int(tc["seed"]))
    np.random.seed(int(tc["seed"]))
    device = get_device(tc.get("device", "auto"))
    train_pairs, val_pairs = split_pairs(fc, "train"), split_pairs(fc, "val")
    if not train_pairs or not val_pairs:
        raise SystemExit("no FMD training/validation FOVs: check configs/fmd.yaml against data/fmd")
    train_fovs, val_fovs = load_fovs(fc, train_pairs), load_fovs(fc, val_pairs)
    iters, bs = int(tc["iters"]), int(tc["batch"])
    lo, hi = (int(v) for v in tc["count_range"])
    ds = FMDCrops(train_fovs, int(tc["crop"]), int(fc["patch"]), (lo, hi), iters * bs)
    nw = int(tc.get("num_workers", 0))
    loader = DataLoader(
        ds, batch_size=bs, shuffle=False, num_workers=nw, drop_last=True, persistent_workers=nw > 0
    )
    model = DnCNNU(
        depth=int(mc["depth"]),
        width=int(mc["width"]),
        detach_var=bool(mc.get("detach_var", True)),
        in_channels=2,
    ).to(device)
    lr, lr_min = float(tc["lr"]), float(tc.get("lr_min", 1e-6))
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    def cosine(s: int) -> float:
        progress = min(s, iters) / iters
        return lr_min / lr + (1 - lr_min / lr) * 0.5 * (1 + math.cos(math.pi * progress))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, cosine)
    print(
        f"{run_dir.name}: {model.n_params():,} params, frames {lo}-{hi}, "
        f"{len(train_fovs)} train / {len(val_fovs)} val FOVs, {iters} iters, device {device}"
    )
    log = open(run_dir / "log.jsonl", "a")
    best, t0, run = -1.0, time.time(), {"mse": 0.0, "nll": 0.0, "n": 0}
    val_every = int(tc.get("val_every", 1000))
    vcounts = tuple(int(n) for n in tc.get("val_counts", (1, 2, 4)))
    key = f"val_psnr_n{vcounts[0]}"
    model.train()
    for step, (x, y) in enumerate(loader, start=1):
        x, y = x.to(device), y.to(device)
        mean, logvar = model(x)
        loss, st = denoise_loss(mean, logvar, y, tc["loss"], float(tc.get("beta", 0.5)))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), float(tc.get("grad_clip", 1.0)))
        opt.step()
        sched.step()
        run["mse"] += st["mse"]
        run["nll"] += st["nll"]
        run["n"] += 1
        if step % val_every == 0 or step == iters:
            v = validate(model, val_fovs, device, vcounts, int(fc["patch"]))
            rec = {
                "step": step,
                "lr": opt.param_groups[0]["lr"],
                "train_psnr": 10 * math.log10(1 / max(run["mse"] / run["n"], 1e-12)),
                "train_nll": run["nll"] / run["n"],
                "minutes": (time.time() - t0) / 60,
                **v,
            }
            log.write(json.dumps(rec) + "\n")
            log.flush()
            run = {"mse": 0.0, "nll": 0.0, "n": 0}
            ps = "/".join(f"{v[f'val_psnr_n{n}']:.2f}" for n in vcounts)
            print(
                f"step {step:6d} | val PSNR (corrected) frames {'/'.join(map(str, vcounts))}: "
                f"{ps} | val NLL {v[f'val_nll_n{vcounts[0]}']:.3f} | {rec['minutes']:.1f} min"
            )
            if v[key] > best:
                best = v[key]
                save_model(model, run_dir / "best_psnr.pt", step=step, val=v)
        if step >= iters:
            break
    save_model(model, run_dir / "final.pt", step=iters)
    log.close()
    summary = {
        "params": model.n_params(),
        "flops_per_pixel": model.flops_per_pixel(),
        "count_range": [lo, hi],
        f"best_{key}": best,
        "minutes": (time.time() - t0) / 60,
        "device": str(device),
        "train_fovs": len(train_fovs),
        "val_fovs": [f"{c}/{f}" for c, f in val_pairs],
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary
