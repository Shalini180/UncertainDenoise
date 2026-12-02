"""Step 20: where to spend the light. Adaptive re-imaging on FMD, with real frames.

Every round: denoise the current image, score every patch with a signal, re-image the top
`frac` of patches with one more frame, repeat. Each signal runs its own trajectory from the same
start (one frame everywhere) and is compared with imaging every patch uniformly at the same
light dose.

Signals (all scores are per patch; higher = re-image first):
  learned_variance    mean predicted error variance of the denoiser (free)
  expected_reduction  learned variance / (frames + 1): if the remaining error shrinks like
                      1/frames, one more frame removes about this much (free)
  U1                  the paper's handcrafted local variance of the input (no network)
  intensity           brightness of the denoised patch (the baseline of Ye et al. 2023)
  gain_net            a small CNN trained to predict the true gain of one more frame
  random, oracle      references; the oracle knows the true gain of every patch

True gain of a patch = MSE reduction when it gets one more frame. It is measured by denoising
the image with every patch re-imaged once and comparing patch errors; the denoiser's receptive
field (21 px) is smaller than a patch (32 px), so a neighbour's extra frame barely matters. The
reference's own noise cancels in this difference in expectation.
Selectivity (0 = random, 1 = oracle) compares the true gain of the chosen patches with the
expected gain of a random choice and of the oracle's choice, in each signal's own state.
"""

from __future__ import annotations

import json
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

from . import fmd, handcrafted
from .config import resolve, save_config
from .fmd_summary import even_subset, summarize
from .fmd_train import load_fovs, model_input, predict_fmd, split_pairs
from .metrics import patch_means
from .models import get_device, load_model
from .router import pairwise_rank_loss

FREE_SIGNALS = ("learned_variance", "expected_reduction", "U1", "intensity", "random", "oracle")
GAIN_SCALE = 255.0**2  # gains in (1/255)^2 units, so typical values are O(1)
LOGVAR_CENTER, LOGVAR_SCALE = -9.0, 2.0


# ---------------------------------------------------------------- gain network


class GainNet(nn.Module):
    """Per-pixel score; averaged over a patch it predicts the patch's gain from one more frame.
    Inputs: frame mean, 1/sqrt(frames), denoised image, denoiser log-variance."""

    def __init__(self, width: int = 16, depth: int = 5):
        super().__init__()
        layers: list[nn.Module] = [nn.Conv2d(4, width, 3, padding=1), nn.ReLU(inplace=True)]
        for _ in range(depth - 2):
            layers += [nn.Conv2d(width, width, 3, padding=2, dilation=2), nn.ReLU(inplace=True)]
        layers.append(nn.Conv2d(width, 1, 3, padding=1))
        self.net = nn.Sequential(*layers)
        self.hparams = {"width": width, "depth": depth}

    def forward(self, x2, mean, logvar):
        return self.net(torch.cat([x2, mean, (logvar - LOGVAR_CENTER) / LOGVAR_SCALE], dim=1))


def save_gain_net(m: GainNet, path, **extra) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": m.state_dict(), "hparams": m.hparams, **extra}, path)


def load_gain_net(path, device="cpu") -> GainNet:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    m = GainNet(**ckpt["hparams"])
    m.load_state_dict(ckpt["state_dict"])
    return m.to(device).eval()


def _t(a, device):
    return torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).to(device)


@torch.no_grad()
def predict_gain_map(net, denoiser, img, counts_px, device) -> np.ndarray:
    x = _t(model_input(img, counts_px), device)[None]
    mean, logvar = denoiser(x)
    return net(x, mean, logvar)[0, 0].float().cpu().numpy()


def _batch(fovs, n, size, patch, count_range, rng):
    xs, xn, refs = [], [], []
    for _ in range(n):
        f = fovs[int(rng.integers(len(fovs)))]
        img, c, nxt, c2, ref = fmd.nested_crop(f, size, patch, count_range, rng)
        k = int(rng.integers(4))  # rotations keep the patch grid
        xs.append(np.rot90(model_input(img, c), k, axes=(1, 2)))
        xn.append(np.rot90(model_input(nxt, c2), k, axes=(1, 2)))
        refs.append(np.rot90(ref, k)[None])
    return (np.ascontiguousarray(np.stack(a)) for a in (xs, xn, refs))


def train_gain_net(cfg: dict, run_dir) -> dict:
    """Learn the true gain of one more frame, per patch, for a frozen denoiser."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    save_config(cfg, run_dir / "config.yaml")
    fc, gc = cfg["fmd"], cfg["fmd_gain"]
    seed = int(gc.get("seed", 0))
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = get_device(gc.get("device", "auto"))
    den = load_model(resolve(gc["denoiser"]), device)
    for prm in den.parameters():
        prm.requires_grad = False
    p, size = int(fc["patch"]), int(gc["crop"])
    train_fovs = load_fovs(fc, split_pairs(fc, "train"))
    val_fovs = load_fovs(fc, split_pairs(fc, "val"))
    net = GainNet(int(gc.get("width", 16)), int(gc.get("depth", 5))).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=float(gc["lr"]))
    iters, bs = int(gc["iters"]), int(gc["batch"])
    cr = tuple(int(v) for v in gc["count_range"])
    print(f"gain_net: {sum(q.numel() for q in net.parameters()):,} params, {iters} iters, {device}")
    log, best, t0 = open(run_dir / "log.jsonl", "a"), -1e9, time.time()
    for step in range(1, iters + 1):
        x, xn, ref = (_t(a, device) for a in _batch(train_fovs, bs, size, p, cr, rng))
        with torch.no_grad():
            m1, lv1 = den(x)
            m2, _ = den(xn)
            gain = F.avg_pool2d((m1 - ref) ** 2 - (m2 - ref) ** 2, p).flatten(1) * GAIN_SCALE
        pred = F.avg_pool2d(net(x, m1, lv1), p).flatten(1)
        loss = F.huber_loss(pred, gain, delta=1.0) + float(gc.get("rank_weight", 1.0)) * (
            pairwise_rank_loss(pred, gain)
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % int(gc.get("val_every", 500)) == 0 or step == iters:
            v = validate_gain_net(net, den, val_fovs, device, p)
            rec = {"step": step, "loss": loss.item(), "minutes": (time.time() - t0) / 60, **v}
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(
                f"step {step:5d} | loss {rec['loss']:.4f} | val selectivity "
                f"{v['val_selectivity']:.3f} (expected_reduction "
                f"{v['val_sel_expected_reduction']:.3f}) | {rec['minutes']:.1f} min"
            )
            if v["val_selectivity"] > best:
                best = v["val_selectivity"]
                save_gain_net(net, run_dir / "best.pt", step=step, val=v)
    log.close()
    if not (run_dir / "best.pt").exists():  # validation never defined: keep the final weights
        save_gain_net(net, run_dir / "best.pt", step=iters)
    summary = {"best_val_selectivity": best, "minutes": (time.time() - t0) / 60}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def validate_gain_net(net, den, fovs, device, patch, frac=0.25, starts=(1, 2)) -> dict:
    """Selectivity of one re-imaging round from uniform starts, on validation FOVs."""
    net.eval()
    tot = {"net": [0.0, 0.0, 0.0], "er": [0.0, 0.0, 0.0]}
    for f in fovs:
        for n in starts:
            acq = f.acquisition(patch, start=n)
            mean, var = predict_fmd(den, acq.image(), acq.count_map(), device)
            g, elig = true_gains(den, f, acq, mean, device)
            k = int(round(frac * g.size))
            gmap = predict_gain_map(net, den, acq.image(), acq.count_map(), device)
            scores = {
                "net": patch_means(gmap, patch),
                "er": patch_means(var, patch) / (acq.counts + 1),
            }
            for name, s in scores.items():
                ch, rnd, orc = _round_gains(g, elig, fmd.top_k_mask(s, elig, k), k)
                for i, val in enumerate((ch, rnd, orc)):
                    tot[name][i] += val
    net.train()
    return {
        "val_selectivity": fmd.selectivity(*tot["net"]),
        "val_sel_expected_reduction": fmd.selectivity(*tot["er"]),
    }


# ---------------------------------------------------------------- one trajectory


def true_gains(den, fov: fmd.FOV, acq: fmd.Acquisition, mean_now, device):
    """(per-patch MSE reduction from one more frame, eligible mask)."""
    eligible = acq.counts < acq.max_frames
    nxt = acq.preview(eligible, k=1)
    counts_next = fmd.patch_to_pixels(np.where(eligible, acq.counts + 1, acq.counts), acq.patch)
    m2, _ = predict_fmd(den, nxt, counts_next.astype(np.float32), device)
    p = acq.patch
    g = patch_means((mean_now - fov.reference) ** 2, p) - patch_means((m2 - fov.reference) ** 2, p)
    return np.where(eligible, g, 0.0), eligible


def _round_gains(g, eligible, mask, k):
    """(gain of the chosen patches, expected gain of a random choice, gain of the oracle)."""
    ge = g[eligible]
    k = min(k, ge.size)
    chosen = float(g[mask].sum())
    rand = float(k * ge.mean()) if ge.size else 0.0
    orc = float(np.sort(ge)[::-1][:k].sum())
    return chosen, rand, orc


def scores_for(signal, acq, img, mean, var, den, gain_net, gains, rng, device):
    p = acq.patch
    if signal == "learned_variance":
        return patch_means(var, p)
    if signal == "expected_reduction":
        return patch_means(var, p) / (acq.counts + 1)
    if signal == "U1":
        return patch_means(handcrafted.u1_spatial(img), p)
    if signal == "intensity":
        return patch_means(mean, p)
    if signal == "gain_net":
        return patch_means(predict_gain_map(gain_net, den, img, acq.count_map(), device), p)
    if signal == "random":
        return rng.random(acq.counts.shape)
    if signal == "oracle":
        return gains
    raise ValueError(signal)


def run_trajectory(den, fov, signal, rounds, frac, device, gain_net=None, patch=32, seed=0):
    """Rounds of re-imaging driven by one signal. One record per round (round 0 = start)."""
    rng = np.random.default_rng([seed, zlib.crc32(f"{fov.config}/{fov.fov}/{signal}".encode())])
    acq = fov.acquisition(patch, start=1)
    k = int(round(frac * acq.counts.size))
    recs = []
    for r in range(rounds + 1):
        img = acq.image()
        mean, var = predict_fmd(den, img, acq.count_map(), device)
        rec = {"round": r, "dose": acq.dose(), "psnr": fmd.psnr_from_mse(fov.corrected_mse(mean))}
        if r < rounds:
            g, elig = true_gains(den, fov, acq, mean, device)
            s = scores_for(signal, acq, img, mean, var, den, gain_net, g, rng, device)
            mask = fmd.top_k_mask(s, elig, k)
            rec["chosen"], rec["random"], rec["oracle"] = _round_gains(g, elig, mask, k)
            acq.acquire(mask, k=1)
        recs.append(rec)
    return recs, acq.counts.copy()


def uniform_curve(den, fov, counts, device, patch=32) -> list[dict]:
    out = []
    for n in counts:
        if n > fov.pool.shape[0]:
            continue
        acq = fov.acquisition(patch, start=n)
        mean, _ = predict_fmd(den, acq.image(), acq.count_map(), device)
        out.append({"dose": float(n), "psnr": fmd.psnr_from_mse(fov.corrected_mse(mean))})
    return out


# ---------------------------------------------------------------- the study


def run_study(cfg: dict, out_dir) -> dict:
    fc, ac = cfg["fmd"], cfg["fmd_acq"]
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = get_device(ac.get("device", "auto"))
    patch, rounds, frac = int(fc["patch"]), int(ac["rounds"]), float(ac["frac"])
    seed = int(ac.get("seed", 0))
    gpath = resolve(ac["gain_net"]) if ac.get("gain_net") else None
    gnet = load_gain_net(gpath, device) if gpath and gpath.exists() else None
    curves, uni, examples = [], [], {}
    for cond in ac["conditions"]:
        den = load_model(resolve(cfg["fmd_eval"]["models"][cond["model"]]), device)
        pairs = even_subset(split_pairs(fc, cond["split"]), cond.get("max_fovs"))
        signals = [
            s
            for s in cond.get("signals", ac["signals"])
            if s != "gain_net" or (gnet is not None and cond["model"] == ac.get("gain_net_for"))
        ]
        sig_list = ", ".join(signals)
        print(f"== {cond['name']}: {len(pairs)} FOVs, denoiser {cond['model']}: {sig_list}")
        t0 = time.time()
        for i, f in enumerate(load_fovs(fc, pairs)):
            key = {"cond": cond["name"], "config": f.config, "fov": f.fov}
            ucurve = uniform_curve(den, f, ac["uniform_counts"], device, patch)
            uni += [{**key, **u} for u in ucurve]
            for s in signals:
                recs, counts = run_trajectory(den, f, s, rounds, frac, device, gnet, patch, seed)
                curves += [{**key, "signal": s, **r} for r in recs]
                if i == 0:
                    examples[f"{cond['name']}__{s}"] = counts
            if i == 0:
                examples[f"{cond['name']}__reference"] = f.reference
                examples[f"{cond['name']}__name"] = np.array(f"{f.config} FOV {f.fov}")
            print(f"   {i + 1}/{len(pairs)} {f.config}/{f.fov} ({(time.time() - t0) / 60:.1f} min)")
    cdf, udf = pd.DataFrame(curves), pd.DataFrame(uni)
    cdf.to_csv(out / "curves.csv", index=False)
    udf.to_csv(out / "uniform.csv", index=False)
    np.savez_compressed(out / "examples.npz", **examples)
    summ = summarize(cdf, udf, n_boot=int(ac.get("n_boot", 1000)), seed=seed)
    summ.to_csv(out / "summary.csv", index=False)
    meta = {"rounds": rounds, "frac": frac, "patch": patch}
    meta["gain_net"] = str(gpath) if gnet else None
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    return {"curves": cdf, "uniform": udf, "summary": summ}
