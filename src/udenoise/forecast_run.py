"""Step 27 runner (torch): pilot frames, forecasts and one-pass allocations, on the same images
as the Step 22 re-imaging study (and Step 20's beyond-training-range condition). The maths is in
forecast.py; this module only produces the per-image table.

Per image, with the light budget B (4 frames per pixel on average):
  pilot       frame 1 everywhere; the denoiser's predicted error map at 1 frame
  probe       frame 2 everywhere; the predicted error at 2 frames, and the measured error: frames
              1 and 2 denoised on their own, (m1 - m2)^2 / 2 per patch
  forecasts   the light saving the optimal allocation would give, from each map (forecast.py)
  policies    oneshot     pilot -> one pass that brings every patch to its allocated count
              probe_pred  pilot + probe -> one pass, allocated by the predicted error
              probe_meas  pilot + probe -> one pass, allocated by the measured error
  even        B frames everywhere
Everything that decides is label-free; the reference only scores the result.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import fmd
from .config import resolve
from .fmd_summary import even_subset
from .fmd_train import load_fovs, predict_fmd, split_pairs
from .forecast import allocate, decay_exponent, forecast, patch_means, spread
from .models import get_device, load_model

ALPHA_MIN, ALPHA_MAX = 0.05, 2.0  # decay exponents are clipped to this range (the model needs alpha > 0)


def train_alpha(den, fovs, counts, patch, device) -> tuple[float, float]:
    """(alpha of the network's mean predicted variance, alpha of its true error) over even
    imaging at `counts`, on validation images of the training microscopes."""
    pv, err = [], []
    for n in counts:
        a, b = [], []
        for f in fovs:
            acq = f.acquisition(patch, start=n)
            m, v = predict_fmd(den, acq.image(), acq.count_map(), device)
            a.append(float(v.mean()))
            b.append(f.corrected_mse(m))
        pv.append(np.mean(a))
        err.append(np.mean(b))
    return decay_exponent(counts, pv), decay_exponent(counts, err)


def run_policy(den, fov, start, weights, alpha, dose, patch, device):
    """Acquire `start` frames everywhere, then one pass to the allocated counts; PSNR."""
    acq = fov.acquisition(patch, start=start)
    c = allocate(weights, alpha, start, dose, acq.max_frames)
    extra = c - acq.counts
    for e in np.unique(extra[extra > 0]):
        acq.acquire(extra == e, k=int(e))
    assert abs(acq.dose() - dose) < 1e-9, acq.dose()
    m, _ = predict_fmd(den, acq.image(), acq.count_map(), device)
    return fmd.psnr_from_mse(fov.corrected_mse(m)), c


def image_record(den, fov, alpha_train, dose, patch, device) -> dict:
    cap = len(fov.pool)
    a1 = fov.acquisition(patch, start=1)
    m1, v1 = predict_fmd(den, a1.image(), a1.count_map(), device)
    m2, _ = predict_fmd(den, fov.pool[1], a1.count_map(), device)  # frame 2 on its own
    a2 = fov.acquisition(patch, start=2)
    _, v2 = predict_fmd(den, a2.image(), a2.count_map(), device)
    p1, p2 = patch_means(v1, patch), patch_means(v2, patch)
    meas = patch_means((m1 - m2) ** 2 / 2, patch)
    alpha_probe = float(np.clip(np.log(p1.mean() / p2.mean()) / np.log(2), ALPHA_MIN, ALPHA_MAX))
    rec = {"alpha_train": alpha_train, "alpha_probe": alpha_probe,
           "spread_pred": spread(p1), "spread_meas": spread(meas)}
    maps = {
        "F_pred1_train": (p1, alpha_train, 1),
        "F_pred1_a1": (p1, 1.0, 1),
        "F_pred2_probe": (p2, alpha_probe, 2),
        "F_meas_probe": (meas, alpha_probe, 2),
        "F_meas_train": (meas, alpha_train, 2),
    }
    for name, (v, a, s) in maps.items():
        f = forecast(v, a, s, dose, cap)
        rec[name], rec[f"{name}_db"] = f["saving"], f["gain_db"]
    rec["psnr_oneshot"], c = run_policy(den, fov, 1, p1, alpha_train, dose, patch, device)
    rec["max_frames_oneshot"] = int(c.max())
    rec["psnr_probe_pred"], _ = run_policy(den, fov, 2, p2, alpha_probe, dose, patch, device)
    rec["psnr_probe_meas"], _ = run_policy(den, fov, 2, meas, alpha_probe, dose, patch, device)
    even = fov.acquisition(patch, start=int(dose))
    m, _ = predict_fmd(den, even.image(), even.count_map(), device)
    rec["psnr_even"] = fmd.psnr_from_mse(fov.corrected_mse(m))
    return rec


def jobs(cfg: dict, runs_dir, lomo_dir) -> list[dict]:
    """One job per trained network: its fmd section, conditions, and where its Step 20/22
    re-imaging results are (to compare with)."""
    from .lomo import run_config

    out = []
    if cfg["forecast"].get("include_edge", True):
        cond = next(c for c in cfg["fmd_acq"]["conditions"] if c["model"] == "edge")
        out.append({"run": "step20_edge", "model": cfg["fmd_eval"]["models"]["edge"],
                    "fmd": cfg["fmd"], "acq_dir": "results_acq", "conditions": [cond]})
    for seed in cfg["lomo"]["seeds"]:
        for fold in cfg["lomo"]["folds"]:
            name = f"{fold['name']}_s{seed}"
            c = run_config(cfg, fold, seed, Path(runs_dir) / name / "final.pt")
            out.append({"run": name, "model": c["fmd_eval"]["models"]["denoiser"],
                        "fmd": c["fmd"], "acq_dir": str(Path(lomo_dir) / name / "acq"),
                        "conditions": c["fmd_acq"]["conditions"]})
    return out


def run_forecast(cfg: dict, out_dir, runs_dir="runs_lomo", lomo_dir="results_lomo") -> pd.DataFrame:
    fcfg = cfg["forecast"]
    out = resolve(out_dir)
    (out / "runs").mkdir(parents=True, exist_ok=True)
    device = get_device(fcfg.get("device", "auto"))
    dose, patch = float(fcfg.get("dose", 4)), int(cfg["fmd"]["patch"])
    for job in jobs(cfg, runs_dir, lomo_dir):
        path = out / "runs" / f"{job['run']}.csv"
        if path.exists():
            continue
        if not resolve(job["model"]).exists():
            print(f"== {job['run']}: no model at {job['model']}, skipped")
            continue
        den = load_model(resolve(job["model"]), device)
        val = load_fovs(job["fmd"], split_pairs(job["fmd"], "val"))
        a_raw, a_true = train_alpha(den, val, fcfg.get("alpha_counts", [1, 2, 4]), patch, device)
        # The error model needs alpha > 0. Clip to the same range as the per-image pilot estimate.
        a_pred = float(np.clip(a_raw, ALPHA_MIN, ALPHA_MAX))
        print(f"== {job['run']}: alpha from training images {a_raw:.2f}, used {a_pred:.2f} "
              f"(true error {a_true:.2f})")
        rows, t0 = [], time.time()
        for cond in job["conditions"]:
            pairs = even_subset(split_pairs(job["fmd"], cond["split"]), cond.get("max_fovs"))
            for i, f in enumerate(load_fovs(job["fmd"], pairs)):
                rec = image_record(den, f, a_pred, dose, patch, device)
                rows.append({"run": job["run"], "cond": cond["name"], "config": f.config,
                             "fov": f.fov, "dose": dose, "acq_dir": job["acq_dir"],
                             "alpha_train_raw": a_raw, "alpha_train_true": a_true, **rec})
                if (i + 1) % 10 == 0 or i + 1 == len(pairs):
                    print(f"   {cond['name']}: {i + 1}/{len(pairs)} "
                          f"({(time.time() - t0) / 60:.1f} min)")
        pd.DataFrame(rows).to_csv(path, index=False)
    files = sorted((out / "runs").glob("*.csv"))
    if not files:
        return pd.DataFrame()
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df.to_csv(out / "forecast.csv", index=False)
    return df
