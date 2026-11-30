"""Fit the handcrafted-uncertainty combiner on VALIDATION images only.

Target: log |error| of the light model (the one whose errors every uncertainty source predicts).
Also fixes the sign of each single component (some components are high where the error is LOW,
e.g. U2 is high in flat regions), so single-component baselines are not penalised for direction.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import classical, handcrafted, metrics
from .config import resolve
from .data import list_images, noisy_test_pairs, train_val_split
from .infer import predict
from .models import get_device, load_model


def fit(cfg: dict, out_dir: str | Path, sigmas=(15, 25, 50)) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    dc = cfg["data"]
    _, val_files = train_val_split(
        list_images(resolve(dc["train_dir"])), int(dc["n_val"]), int(dc["split_seed"])
    )
    device = get_device(cfg["eval"].get("device", "auto"))
    light = load_model(resolve(cfg["eval"]["light_models"][0]), device)
    feats, errs, corr = [], [], {k: [] for k in handcrafted.COMPONENTS}
    for s in sigmas:
        for _, clean, noisy in noisy_test_pairs(val_files, s, seed=777):
            mean, _ = predict(light, noisy, device)
            err = mean - clean
            comps = handcrafted.components(noisy, classical.all_classical(noisy))
            feats.append(handcrafted.feature_stack(comps))
            errs.append(np.abs(err))
            for k in handcrafted.COMPONENTS:
                corr[k].append(metrics.spearman(comps[k], np.abs(err)))
    comb = handcrafted.Combiner().fit(feats, errs)
    comb.save(out / "combiner.pkl")
    signs = {k: float(np.sign(np.mean(v)) or 1.0) for k, v in corr.items()}
    (out / "signs.json").write_text(json.dumps(signs, indent=2))
    report = {
        "val_images": len(val_files),
        "sigmas": list(sigmas),
        "mean_spearman_px_per_component": {k: float(np.mean(v)) for k, v in corr.items()},
        "signs": signs,
        "notes": handcrafted.COMPONENT_NOTES,
    }
    (out / "fit_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report["mean_spearman_px_per_component"], indent=2))
    return report
