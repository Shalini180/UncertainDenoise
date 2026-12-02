"""Step 20 summaries (numpy/pandas only, so they can be tested without torch).

Inputs are the study's tables: curves (one row per condition, field of view, signal and round:
dose, corrected PSNR, and the true gains of the chosen / random / oracle patches) and uniform
(one row per condition, field of view and uniform frame count: dose, corrected PSNR).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import fmd


def even_subset(pairs, n):
    """At most n pairs, spread evenly over the list (all configurations stay represented)."""
    if not n or len(pairs) <= n:
        return pairs
    return [pairs[i] for i in np.linspace(0, len(pairs) - 1, int(n)).round().astype(int)]


def _uniform_at(udf_fov: pd.DataFrame, dose: float) -> float:
    u = udf_fov.sort_values("dose")
    return float(np.interp(np.log(dose), np.log(u["dose"]), u["psnr"]))


def _equivalent_dose(udf_mean: pd.DataFrame, psnr: float) -> float:
    """Uniform dose that reaches `psnr` (log-dose interpolation); nan beyond the measured range."""
    u = udf_mean.sort_values("dose")
    if psnr > u["psnr"].max() or psnr < u["psnr"].min():
        return float("nan")
    return float(np.exp(np.interp(psnr, u["psnr"], np.log(u["dose"]))))


def summarize(cdf: pd.DataFrame, udf: pd.DataFrame, n_boot: int = 1000, seed: int = 0):
    """Per condition and signal: PSNR at dose 2 and at the end, the gain over uniform imaging at
    the same dose (with a 95% bootstrap interval over fields of view), the share of fields of view
    where adaptive beats uniform, the light saving, and selectivity (first round and overall)."""
    rng = np.random.default_rng(seed)
    rows = []
    for (cond, sig), g in cdf.groupby(["cond", "signal"], sort=False):
        u = udf[udf["cond"] == cond]
        last = int(g["round"].max())
        per_fov = []
        for (config, fov), h in g.groupby(["config", "fov"]):
            uf = u[(u["config"] == config) & (u["fov"] == fov)]
            end = h[h["round"] == last].iloc[0]
            mid = h.iloc[(h["dose"] - 2.0).abs().argmin()]
            rnd = h[h["round"] < last]
            per_fov.append(
                {
                    "psnr_d2": mid["psnr"],
                    "gain_d2": mid["psnr"] - _uniform_at(uf, mid["dose"]),
                    "psnr_end": end["psnr"],
                    "gain_end": end["psnr"] - _uniform_at(uf, end["dose"]),
                    "dose_end": end["dose"],
                    "ch": rnd["chosen"].sum(),
                    "rd": rnd["random"].sum(),
                    "or": rnd["oracle"].sum(),
                    "ch1": rnd[rnd["round"] == 0]["chosen"].sum(),
                    "rd1": rnd[rnd["round"] == 0]["random"].sum(),
                    "or1": rnd[rnd["round"] == 0]["oracle"].sum(),
                }
            )
        pf = pd.DataFrame(per_fov)
        boot = rng.integers(0, len(pf), size=(n_boot, len(pf)))
        gains = pf["gain_end"].to_numpy()[boot].mean(1)
        sels = [fmd.selectivity(*(pf[c].to_numpy()[b].sum() for c in ("ch", "rd", "or")))
                for b in boot[: min(n_boot, 400)]]
        umean = u.groupby("dose")["psnr"].mean().reset_index()
        eq = _equivalent_dose(umean, pf["psnr_end"].mean())
        rows.append(
            {
                "cond": cond,
                "signal": sig,
                "n_fovs": len(pf),
                "dose_end": pf["dose_end"].mean(),
                "psnr_d2": pf["psnr_d2"].mean(),
                "gain_vs_uniform_d2": pf["gain_d2"].mean(),
                "psnr_end": pf["psnr_end"].mean(),
                "gain_vs_uniform_end": pf["gain_end"].mean(),
                "gain_end_ci_lo": float(np.percentile(gains, 2.5)),
                "gain_end_ci_hi": float(np.percentile(gains, 97.5)),
                "beats_uniform_share": float((pf["gain_end"] > 0).mean()),
                "uniform_dose_equivalent": eq,
                "light_saving": 1 - pf["dose_end"].mean() / eq if np.isfinite(eq) else float("nan"),
                "selectivity_round1": fmd.selectivity(
                    pf["ch1"].sum(), pf["rd1"].sum(), pf["or1"].sum()
                ),
                "selectivity": fmd.selectivity(pf["ch"].sum(), pf["rd"].sum(), pf["or"].sum()),
                "selectivity_ci_lo": float(np.nanpercentile(sels, 2.5)),
                "selectivity_ci_hi": float(np.nanpercentile(sels, 97.5)),
            }
        )
    return pd.DataFrame(rows)


def aggregate_runs(rows: pd.DataFrame) -> pd.DataFrame:
    """Combine per-run study summaries (columns fold, seed, cond, signal, ...) across seeds:
    mean, standard deviation, minimum and maximum of the gain over uniform imaging, the light
    saving and the selectivity, plus how many seeds beat uniform imaging on average."""
    metrics = ["gain_vs_uniform_end", "light_saving", "selectivity"]
    g = rows.groupby(["fold", "cond", "signal"], sort=False)
    out = g[metrics].agg(["mean", "std", "min", "max"])
    out.columns = [f"{m}_{s}" for m, s in out.columns]
    out["n_seeds"] = g.size()
    out["seeds_beating_uniform"] = g["gain_vs_uniform_end"].apply(lambda s: int((s > 0).sum()))
    return out.reset_index()
