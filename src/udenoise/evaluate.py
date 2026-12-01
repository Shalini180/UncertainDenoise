"""Full evaluation: denoising quality, uncertainty quality, and uncertainty-guided routing.

Test conditions: synthetic Gaussian noise on Set12 / BSD68 at sigma 15, 25, 50 (seen range) and
70 (out of range), plus real-noise pairs (your phone bursts, SIDD) when present. Nothing here is
used for training or for choosing hyper-parameters.

The uncertainty sources all try to predict the error of the SAME light model (ensemble member 0):
    aleatoric            its learned variance head (free)
    tta                  spread of its 8 flip/rotation predictions (7 extra passes)
    ensemble_epistemic   spread of K independently trained light models (K-1 extra passes)
    ensemble_total       aleatoric + epistemic variance
    handcrafted          the paper's components + learned combiner (CPU)
    U1/U3/U6             single handcrafted components, sign fixed on validation data
    random               lower reference; oracle = the true |error| (upper reference)
"""

from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from . import classical, handcrafted, metrics, routing
from .config import resolve, save_config
from .data import list_images, noisy_test_pairs, real_test_pairs
from .infer import predict, predict_ensemble, predict_tta, timed
from .models import get_device, load_model

STD_SOURCES = ("aleatoric", "tta", "ensemble_epistemic", "ensemble_total", "handcrafted")
SINGLE = ("U1_spatial", "U3_disagreement", "U6_texture")


def iter_conditions(cfg: dict):
    """Yield (set_name, condition_label, list of (name, clean, noisy))."""
    for ts in cfg["data"]["test_sets"]:
        d = resolve(ts["dir"])
        if not d.is_dir():
            print(f"skipping {ts['name']}: {d} not found")
            continue
        if ts["kind"] == "synthetic":
            files = list_images(d)
            for s in ts["sigmas"]:
                yield ts["name"], f"sigma{s}", list(noisy_test_pairs(files, s, seed=0))
        else:
            pairs = list(real_test_pairs(d))
            if pairs:
                yield ts["name"], "real", pairs


def evaluate(cfg: dict, out_dir: str | Path) -> dict:
    ec = cfg["eval"]
    out = Path(out_dir)
    (out / "per_image").mkdir(parents=True, exist_ok=True)
    (out / "examples").mkdir(exist_ok=True)
    save_config(cfg, out / "eval_config.yaml")
    device = get_device(ec.get("device", "auto"))
    lights = [load_model(resolve(p), device) for p in ec["light_models"]]
    heavy = load_model(resolve(ec["heavy_model"]), device)
    comb = handcrafted.Combiner.load(resolve(ec["combiner"]))
    signs = json.loads((resolve(ec["combiner"]).parent / "signs.json").read_text())
    extra_combs = {}
    for name, path in (ec.get("extra_combiners") or {}).items():
        if not path:  # disabled in this config
            continue
        if resolve(path).exists():
            extra_combs[name] = handcrafted.Combiner.load(resolve(path))
        else:
            print(f"combiner {name}: {path} not found, skipped")
    std_names = set(STD_SOURCES) | set(extra_combs)
    routers = {}
    for name, path in (ec.get("routers") or {}).items():
        if not path:  # disabled in this config
            continue
        if not resolve(path).exists():
            print(f"router {name}: {path} not found, skipped")
            continue
        from .router import load_router, predict_gain  # torch only when a router is used

        routers[name] = load_router(resolve(path), device)
    K, p = len(lights), int(ec.get("patch", 32))
    f_light, f_heavy = lights[0].flops_per_pixel(), heavy.flops_per_pixel(with_var=False)
    extra = {
        "aleatoric": 0,
        "tta": 7 * f_light,
        "ensemble_epistemic": (K - 1) * f_light,
        "ensemble_total": (K - 1) * f_light,
        "handcrafted": 0,
        "random": 0,
        "oracle": 0,
        **{s: 0 for s in SINGLE},
        **{n: r.flops_per_pixel() for n, r in routers.items()},
        **{n: 0 for n in extra_combs},
    }
    fractions = routing.DEFAULT_FRACTIONS
    den_rows, unc_rows, time_rows = [], [], []
    curves = defaultdict(list)  # (set, cond, source) -> list of routing PSNR arrays
    sparse = defaultdict(list)  # (set, cond, source) -> list of sparsification arrays
    calib = defaultdict(list)  # (set, cond, source) -> (pred_std, err) samples
    rng = np.random.default_rng(0)

    for set_name, cond, items in iter_conditions(cfg):
        print(f"== {set_name} {cond}: {len(items)} images ({time.strftime('%H:%M:%S')})")
        for idx, (name, clean, noisy) in enumerate(items):
            cls, t_cls = timed(classical.all_classical, noisy)
            comps, t_comp = timed(handcrafted.components, noisy, cls)
            feats = handcrafted.feature_stack(comps)
            hc, t_comb = timed(comb.predict_std_map, feats, noisy.shape)
            (light_mean, light_var), t_light = timed(
                predict, lights[0], noisy, device, device=device
            )
            ens, t_ens = timed(predict_ensemble, lights, noisy, device, device=device)
            tta, t_tta = timed(predict_tta, lights[0], noisy, device, device=device)
            (heavy_mean, _), t_heavy = timed(predict, heavy, noisy, device, device=device)
            time_rows.append(
                {
                    "set": set_name,
                    "cond": cond,
                    "image": name,
                    "pixels": noisy.size,
                    "light_s": t_light,
                    "heavy_s": t_heavy,
                    "tta_s": t_tta,
                    "ensemble_s": t_ens,
                    "handcrafted_s": t_cls + t_comp + t_comb,
                    "classical_filters_s": t_cls,
                }
            )

            outputs = {
                "noisy": noisy,
                **cls,
                "light": light_mean,
                "light_tta": tta["mean"],
                "ensemble": ens["mean"],
                "heavy": heavy_mean,
            }
            for m, img in outputs.items():
                den_rows.append(
                    {
                        "set": set_name,
                        "cond": cond,
                        "image": name,
                        "method": m,
                        "psnr": metrics.psnr(clean, img),
                        "ssim": metrics.ssim(clean, img),
                    }
                )

            err = light_mean - clean
            maps = {
                "aleatoric": np.sqrt(light_var),
                "tta": np.sqrt(tta["tta_var"]),
                "ensemble_epistemic": np.sqrt(ens["epistemic"]),
                "ensemble_total": np.sqrt(light_var + ens["epistemic"]),
                "handcrafted": hc,  # already a std (Combiner.predict_std_map)
                **{n: c.predict_std_map(feats, noisy.shape) for n, c in extra_combs.items()},
                **{s: signs[s] * comps[s] for s in SINGLE},
                "random": rng.random(err.shape).astype(np.float32),
                "oracle": np.abs(err),
            }
            for src, u in maps.items():
                rep = metrics.uncertainty_report(u, err, p, std_units=src in std_names)
                unc_rows.append(
                    {"set": set_name, "cond": cond, "image": name, "source": src, **rep}
                )
                sp = metrics.sparsification(u, err)
                sparse[(set_name, cond, src)].append(sp["model"])
                if src in std_names:
                    k = rng.choice(err.size, size=min(20000, err.size), replace=False)
                    calib[(set_name, cond, src)].append((u.ravel()[k], err.ravel()[k]))
                mode = src if src in ("random", "oracle") else "score"
                curves[(set_name, cond, src)].append(
                    routing.route_curve(
                        clean, light_mean, heavy_mean, u, p, fractions, mode=mode, seed=idx
                    )
                )
            for rname, router in routers.items():
                g, t_r = timed(
                    predict_gain, router, noisy, light_mean, light_var, device, device=device
                )
                time_rows[-1][f"{rname}_s"] = t_r
                curves[(set_name, cond, rname)].append(
                    routing.route_curve(clean, light_mean, heavy_mean, g, p, fractions)
                )
            sparse[(set_name, cond, "oracle_curve")].append(
                metrics.sparsification(np.abs(err), err)["oracle"]
            )
            if idx < int(ec.get("n_examples", 2)):
                np.savez_compressed(
                    out / "examples" / f"{set_name}_{cond}_{name}.npz",
                    clean=clean,
                    noisy=noisy,
                    light=light_mean,
                    heavy=heavy_mean,
                    **{f"u_{k}": v for k, v in maps.items() if k != "random"},
                )

    den = pd.DataFrame(den_rows)
    unc = pd.DataFrame(unc_rows)
    tim = pd.DataFrame(time_rows)
    den.to_csv(out / "per_image" / "denoising.csv", index=False)
    unc.to_csv(out / "per_image" / "uncertainty.csv", index=False)
    tim.to_csv(out / "timing.csv", index=False)

    den_sum = den.groupby(["set", "cond", "method"])[["psnr", "ssim"]].mean().reset_index()
    den_sum.to_csv(out / "denoising.csv", index=False)
    agg = {c: "mean" for c in ("spearman_px", "spearman_patch", "ause", "ence", "nll") if c in unc}
    unc_sum = unc.groupby(["set", "cond", "source"]).agg(agg).reset_index()
    unc_sum.to_csv(out / "uncertainty.csv", index=False)

    route_rows = []
    for (s, c, src), arrs in curves.items():
        mean_curve = np.mean(arrs, axis=0)
        for f, v in zip(fractions, mean_curve, strict=True):
            route_rows.append(
                {
                    "set": s,
                    "cond": c,
                    "source": src,
                    "fraction": float(f),
                    "psnr": float(v),
                    "gflops_per_mpix": (f_light + extra[src] + f * f_heavy) / 1e3,
                }
            )
    route = pd.DataFrame(route_rows)
    route.to_csv(out / "routing.csv", index=False)
    sp_rows = []
    for (s, c, src), arrs in sparse.items():
        for f, v in zip(metrics.FRACTIONS, np.mean(arrs, axis=0), strict=True):
            sp_rows.append(
                {"set": s, "cond": c, "source": src, "fraction": float(f), "rmse": float(v)}
            )
    pd.DataFrame(sp_rows).to_csv(out / "sparsification.csv", index=False)
    cal_rows = []
    for (s, c, src), samples in calib.items():
        u = np.concatenate([a for a, _ in samples])
        e = np.concatenate([b for _, b in samples])
        cb = metrics.calibration_bins(u, e)
        for rmv, rmse in zip(cb["rmv"], cb["rmse"], strict=True):
            cal_rows.append({"set": s, "cond": c, "source": src, "pred_std": rmv, "obs_rmse": rmse})
    pd.DataFrame(cal_rows).to_csv(out / "calibration.csv", index=False)

    budget = float(ec.get("budget_fraction", 0.25))
    cap = []
    for (s, c), g in route.groupby(["set", "cond"]):
        at = g[np.isclose(g["fraction"], budget)].set_index("source")["psnr"]
        base = g[(g["fraction"] == 0) & (g["source"] == "oracle")]["psnr"].iloc[0]
        top = at.get("oracle", np.nan) - base
        rnd = at.get("random", np.nan)
        for src, v in at.items():
            cap.append(
                {
                    "set": s,
                    "cond": c,
                    "source": src,
                    f"psnr_at_{budget:.2f}": v,
                    "gain_db": v - base,
                    "share_of_oracle_gain": (v - base) / top if top > 0 else np.nan,
                    # how much of the oracle's advantage OVER RANDOM the signal keeps: random
                    # routing gets better when the heavy model's gain is spread evenly, so this
                    # isolates the value of choosing patches
                    "selectivity": (v - rnd) / (top + base - rnd)
                    if top + base - rnd > 0
                    else np.nan,
                }
            )
    pd.DataFrame(cap).to_csv(out / "routing_summary.csv", index=False)
    meta = {
        "K": K,
        "patch": p,
        "light_flops_per_pixel": f_light,
        "heavy_flops_per_pixel": f_heavy,
        "budget_fraction": budget,
        "light_params": lights[0].n_params(),
        "heavy_params": heavy.n_params(),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"results -> {out}")
    return meta
