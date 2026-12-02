"""Step 22: leave one microscope out, with several training seeds.

For each fold (train on two microscope types, hold out the third) and each seed: train the
microscopy denoiser (fmd_train), measure denoising and uncertainty (fmd_eval), and run the
re-imaging study (fmd_acq) on held-out fields of view of the training microscopes ("seen") and
on fields of view of the held-out microscope ("unseen"). Every piece is skipped if its output
already exists, so the run can be stopped and resumed. Seeds are the outer loop, so after the
first pass every fold has one seed.
"""

from __future__ import annotations

import copy
import shutil
from pathlib import Path

import pandas as pd

from .config import resolve, save_config
from .fmd_summary import aggregate_runs

FOLD_TITLES = {
    "hold_confocal": "Confocal held out",
    "hold_twophoton": "Two-photon held out",
    "hold_widefield": "Wide-field held out",
}


def run_config(cfg: dict, fold: dict, seed: int, model_path: Path) -> dict:
    lc = cfg["lomo"]
    c = copy.deepcopy(cfg)
    c["fmd"]["train_configs"] = list(fold["train"])
    c["fmd"]["shift_configs"] = list(fold["test"])
    c["fmd_train"]["seed"] = int(seed)
    c["fmd_eval"]["models"] = {"denoiser": str(model_path)}
    c["fmd_eval"]["counts"] = list(lc.get("denoise_counts", [1, 4]))
    c["fmd_eval"]["nlm"] = False
    c["fmd_acq"]["signals"] = list(lc["signals"])
    c["fmd_acq"]["gain_net"] = None
    c["fmd_acq"]["conditions"] = [
        {"name": "seen", "split": "test", "model": "denoiser"},
        {
            "name": "unseen",
            "split": "shift",
            "model": "denoiser",
            "max_fovs": lc.get("unseen_max_fovs"),
        },
    ]
    return c


def run_lomo(cfg: dict, runs_dir, out_dir, seeds=None) -> pd.DataFrame:
    from .fmd_acq import run_study
    from .fmd_eval import evaluate_fmd
    from .fmd_train import train_fmd

    lc = cfg["lomo"]
    runs_dir, out_dir = Path(runs_dir), Path(out_dir)
    for seed in seeds if seeds is not None else lc["seeds"]:
        for fold in lc["folds"]:
            name = f"{fold['name']}_s{seed}"
            rdir, odir = runs_dir / name, out_dir / name
            model = rdir / "final.pt"
            c = run_config(cfg, fold, seed, model)
            reuse = (lc.get("reuse") or {}).get(name)
            if not model.exists() and reuse and resolve(reuse).exists():
                rdir.mkdir(parents=True, exist_ok=True)
                shutil.copy(resolve(reuse), model)
                save_config(c, rdir / "config.yaml")
                print(f"== {name}: reusing {reuse}")
            if not model.exists():
                print(f"== {name}: training")
                train_fmd(c, rdir)
            if not (odir / "denoise" / "denoising.csv").exists():
                print(f"== {name}: denoising and uncertainty")
                evaluate_fmd(c, odir / "denoise")
            if not (odir / "acq" / "summary.csv").exists():
                print(f"== {name}: re-imaging study")
                run_study(c, odir / "acq")
            collect(cfg, out_dir)
        print(f"== seed {seed} complete for every fold")
    return collect(cfg, out_dir)


def collect(cfg: dict, out_dir) -> pd.DataFrame:
    """Gather every finished run into runs.csv / denoise.csv and the seed aggregate."""
    out_dir = Path(out_dir)
    rows, den = [], []
    for fold in cfg["lomo"]["folds"]:
        for seed in cfg["lomo"]["seeds"]:
            d = out_dir / f"{fold['name']}_s{seed}"
            tag = {"fold": fold["name"], "seed": seed}
            if (d / "acq" / "summary.csv").exists():
                rows.append(pd.read_csv(d / "acq" / "summary.csv").assign(**tag))
            if (d / "denoise" / "denoising.csv").exists():
                den.append(pd.read_csv(d / "denoise" / "denoising.csv").assign(**tag))
    if not rows:
        return pd.DataFrame()
    runs = pd.concat(rows, ignore_index=True)
    runs.to_csv(out_dir / "runs.csv", index=False)
    if den:
        pd.concat(den, ignore_index=True).to_csv(out_dir / "denoise.csv", index=False)
    agg = aggregate_runs(runs)
    agg.to_csv(out_dir / "aggregate.csv", index=False)
    return agg
