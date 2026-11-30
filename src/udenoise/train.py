"""Training loop: blind Gaussian denoising on Train400 patches, validation on held-out images.

The final checkpoint (end of a cosine schedule, as in standard DnCNN training) is the one used
for evaluation; validation curves are logged to choose iteration budgets, never test sets.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .config import resolve, save_config
from .data import list_images, load_gray, noisy_test_pairs, train_val_split
from .infer import predict
from .losses import denoise_loss
from .metrics import gaussian_nll, psnr
from .models import DnCNNU, get_device, save_model
from .torch_data import PatchDataset


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def validate(model, val_files, device, sigmas=(15, 25, 50)) -> dict:
    model.eval()
    out = {}
    for s in sigmas:
        ps, nl = [], []
        for _, clean, noisy in noisy_test_pairs(val_files, s, seed=12345):
            mean, var = predict(model, noisy, device)
            ps.append(psnr(clean, mean))
            nl.append(gaussian_nll(mean - clean, var))
        out[f"val_psnr_s{s}"] = float(np.mean(ps))
        out[f"val_nll_s{s}"] = float(np.mean(nl))
    model.train()
    return out


def train(cfg: dict, run_dir: str | Path) -> dict:
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    save_config(cfg, run_dir / "config.yaml")
    mc, tc, dc = cfg["model"], cfg["train"], cfg["data"]
    set_seed(int(tc["seed"]))
    device = get_device(tc.get("device", "auto"))

    files = list_images(resolve(dc["train_dir"]))
    train_files, val_files = train_val_split(files, int(dc["n_val"]), int(dc["split_seed"]))
    for f in val_files:  # fail early on unreadable files
        load_gray(f)
    iters, bs = int(tc["iters"]), int(tc["batch"])
    ds = PatchDataset(train_files, int(tc["patch"]), tuple(tc["sigma_range"]), length=iters * bs)
    nw = int(tc.get("num_workers", 0))
    loader = DataLoader(
        ds, batch_size=bs, shuffle=False, num_workers=nw, drop_last=True, persistent_workers=nw > 0
    )

    model = DnCNNU(
        depth=int(mc["depth"]), width=int(mc["width"]), detach_var=bool(mc.get("detach_var", True))
    ).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=float(tc["lr"]))
    lr_min = float(tc.get("lr_min", 1e-6))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: (
            (lr_min / float(tc["lr"]))
            + (1 - lr_min / float(tc["lr"])) * 0.5 * (1 + math.cos(math.pi * min(s, iters) / iters))
        ),
    )
    print(
        f"{run_dir.name}: {model.n_params():,} params, {model.flops_per_pixel():,} FLOPs/pixel, "
        f"{len(train_files)} train / {len(val_files)} val images, {iters} iters, device {device}"
    )

    log = open(run_dir / "log.jsonl", "a")
    best, t0, run = -1.0, time.time(), {"mse": 0.0, "nll": 0.0, "n": 0}
    val_every = int(tc.get("val_every", 2000))
    model.train()
    for step, (noisy, clean, _) in enumerate(loader, start=1):
        noisy, clean = noisy.to(device), clean.to(device)
        mean, logvar = model(noisy)
        loss, st = denoise_loss(mean, logvar, clean, tc["loss"], float(tc.get("beta", 0.5)))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), float(tc.get("grad_clip", 1.0)))
        opt.step()
        sched.step()
        run["mse"] += st["mse"]
        run["nll"] += st["nll"]
        run["n"] += 1
        if step % val_every == 0 or step == iters:
            v = validate(model, val_files, device)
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
            print(
                f"step {step:6d} | train PSNR {rec['train_psnr']:.2f} | val PSNR σ15/25/50 "
                f"{v['val_psnr_s15']:.2f}/{v['val_psnr_s25']:.2f}/{v['val_psnr_s50']:.2f} | "
                f"val NLL σ25 {v['val_nll_s25']:.3f} | {rec['minutes']:.1f} min"
            )
            if v["val_psnr_s25"] > best:
                best = v["val_psnr_s25"]
                save_model(model, run_dir / "best_psnr.pt", step=step, val=v)
        if step >= iters:
            break
    save_model(model, run_dir / "final.pt", step=iters)
    log.close()
    summary = {
        "params": model.n_params(),
        "flops_per_pixel": model.flops_per_pixel(),
        "best_val_psnr_s25": best,
        "minutes": (time.time() - t0) / 60,
        "device": str(device),
        "val_images": [f.name for f in val_files],
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary
