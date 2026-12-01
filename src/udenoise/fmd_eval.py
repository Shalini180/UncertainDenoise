"""Step 19 evaluation: denoising quality and uncertainty on FMD test images, uniformly imaged.

Two test conditions: 'seen' (held-out fields of view of the microscopes used in training) and
'unseen' (every field of view of a microscope type never used in training). Frame counts beyond
a model's training range test the training edge on real noise.
PSNR is noise-corrected (fmd.FOV.corrected_mse); uncertainty metrics compare against the
measured error (estimate - reference), whose reference noise is small and the same for every
source.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import classical, fmd, handcrafted
from .config import resolve
from .metrics import ssim, uncertainty_report


def evaluate_fmd(cfg: dict, out_dir: str | Path, model_paths: dict[str, str] | None = None) -> dict:
    from .fmd_train import load_fovs, predict_fmd, split_pairs
    from .models import get_device, load_model

    fc, ec = cfg["fmd"], cfg["fmd_eval"]
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = get_device(ec.get("device", "auto"))
    paths = model_paths or ec["models"]
    models = {n: load_model(resolve(p), device) for n, p in paths.items() if resolve(p).exists()}
    if not models:
        raise SystemExit(f"no trained FMD model found among {list(paths.values())}")
    patch = int(fc["patch"])
    counts = [int(n) for n in ec["counts"]]
    den, unc = [], []
    for cond in ("seen", "unseen"):
        pairs = split_pairs(fc, "test" if cond == "seen" else "shift")
        print(f"== {cond}: {len(pairs)} fields of view")
        for f in load_fovs(fc, pairs):
            for n in counts:
                if n > f.pool.shape[0]:
                    continue
                acq = f.acquisition(patch, start=n)
                img, cmap = acq.image(), acq.count_map()
                key = {"cond": cond, "config": f.config, "fov": f.fov, "frames": n}
                ests = {"noisy": img}
                if ec.get("nlm", True):
                    ests["nlm"] = classical.nlm(img)
                u1 = handcrafted.u1_spatial(img)  # the paper's U1: no network needed
                for name, m in models.items():
                    mean, var = predict_fmd(m, img, cmap, device)
                    ests[name] = mean
                    err = mean - f.reference
                    signals = (("learned_variance", np.sqrt(var), True), ("U1", u1, False))
                    for src, u, std in signals:
                        r = uncertainty_report(u, err, patch, std_units=std)
                        unc.append({**key, "model": name, "source": src, **r})
                for meth, est in ests.items():
                    den.append(
                        {
                            **key,
                            "method": meth,
                            "psnr": fmd.psnr_from_mse(f.corrected_mse(est)),
                            "ssim": ssim(f.reference, est),
                        }
                    )
    den_df, unc_df = pd.DataFrame(den), pd.DataFrame(unc)
    den_df.to_csv(out / "denoising_per_fov.csv", index=False)
    unc_df.to_csv(out / "uncertainty_per_fov.csv", index=False)
    den_sum = den_df.groupby(["cond", "frames", "method"])[["psnr", "ssim"]].mean().reset_index()
    unc_sum = (
        unc_df.groupby(["cond", "frames", "model", "source"])[
            ["spearman_patch", "ause", "ence", "nll"]
        ]
        .mean()
        .reset_index()
    )
    den_sum.to_csv(out / "denoising.csv", index=False)
    unc_sum.to_csv(out / "uncertainty.csv", index=False)
    meta = {"models": {n: str(p) for n, p in paths.items() if n in models}, "counts": counts}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    return {"denoising": den_sum, "uncertainty": unc_sum}
