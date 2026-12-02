"""Step 27: know before you adapt (numpy/pandas only, so it is tested without torch).

A pilot frame tells the denoiser where its error is. Suppose patch i's error after c frames
behaves like v_i * (c / c0) ** -alpha, where v_i is the error at the c0 frames taken so far.
Then the light budget that minimises the total error gives each patch frames in proportion to
v_i ** (1 / (1 + alpha)) above the c0 it already has (water-filling; alpha = 1 is Neyman
allocation from survey sampling), and the light that allocation saves over even imaging
follows in closed form, before any extra light is spent:

    E_adapt = mean(v * (c / c0) ** -alpha)
    d_eq    = c0 * (mean(v) / E_adapt) ** (1 / alpha)    # even dose with the same error
    saving  = 1 - B / d_eq                                 # B = the light budget (dose)

With no floor and alpha = 1 this is 1 - mean(sqrt(v)) ** 2 / mean(v): the saving is a property
of how unevenly the error is spread, and it is 0 when the error is the same everywhere.

Where v comes from (all label-free):
  predicted   the denoiser's variance head
  measured    two pilot frames denoised separately: E[(m1 - m2) ** 2] / 2 is the variance of a
              one-frame estimate (the shared bias cancels), so it needs no calibration
And alpha: either from the network's own predicted variance on the training microscopes'
validation images ("train"), or from this image's pilot and probe frames ("probe").
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .fmd_summary import _uniform_at


def patch_means(a: np.ndarray, p: int) -> np.ndarray:
    h, w = (a.shape[0] // p) * p, (a.shape[1] // p) * p
    return a[:h, :w].reshape(h // p, p, w // p, p).mean(axis=(1, 3))


def decay_exponent(doses, values) -> float:
    """alpha in values ~ doses ** -alpha (least squares in log-log)."""
    d, v = np.log(np.asarray(doses, float)), np.log(np.maximum(np.asarray(values, float), 1e-30))
    return float(-np.polyfit(d, v, 1)[0])


def allocate(v, alpha: float, start: int, dose: float, cap: int, integer: bool = True):
    """Frames per patch: each in [start, cap], mean = dose (exactly, when integer), and above
    the floor proportional to v ** (1 / (1 + alpha)) (water-filling on a common scale)."""
    v = np.asarray(v, dtype=np.float64)
    w = np.power(np.maximum(v, 1e-30), 1.0 / (1.0 + alpha)).ravel()
    w = w / w.max()
    n = w.size
    total = dose * n
    if total <= start * n or np.ptp(w) == 0:
        c = np.full(n, max(float(start), min(float(dose), float(cap))))
    elif total >= cap * n:
        c = np.full(n, float(cap))
    else:
        lo, hi = 0.0, cap / w.min()
        for _ in range(200):
            lam = 0.5 * (lo + hi)
            if np.clip(lam * w, start, cap).sum() < total:
                lo = lam
            else:
                hi = lam
        c = np.clip(hi * w, start, cap)
    if integer:
        base = np.floor(c + 1e-9)
        rem = int(np.clip(round(total), start * n, cap * n)) - int(base.sum())
        if rem > 0:
            frac = np.where(base < cap, c - base, -1.0)
            base[np.argsort(-frac, kind="stable")[:rem]] += 1
        elif rem < 0:
            frac = np.where(base > start, c - base, 2.0)
            base[np.argsort(frac, kind="stable")[: -rem]] -= 1
        c = base.astype(int)
    return c.reshape(v.shape)


def forecast(v, alpha: float, start: float, dose: float, cap: float) -> dict:
    """Predicted gain (dB) and light saving of the optimal allocation over even imaging."""
    v = np.maximum(np.asarray(v, dtype=np.float64), 1e-30)
    c = allocate(v, alpha, start, dose, cap, integer=False)
    e_adapt = float(np.mean(v * (c / start) ** -alpha))
    e_even = float(np.mean(v) * (dose / start) ** -alpha)
    d_eq = start * (float(np.mean(v)) / e_adapt) ** (1.0 / alpha)
    return {"gain_db": 10 * np.log10(e_even / e_adapt), "saving": 1 - dose / d_eq}


def spread(v) -> float:
    """Coefficient of variation of a per-patch map (how uneven it is)."""
    v = np.asarray(v, dtype=np.float64)
    return float(v.std() / max(v.mean(), 1e-30))


# ---------------------------------------------------------------- analysis

POLICIES = {
    "expected_reduction": "Expected reduction, 12 rounds",
    "oneshot": "One pass after 1 pilot frame",
    "probe_pred": "One pass after 2 pilot frames (predicted error)",
    "probe_meas": "One pass after 2 pilot frames (measured error)",
    "oracle": "Greedy oracle, 12 rounds",
}
FORECASTS = {
    "F_pred1_train": "predicted error, 1 frame, alpha from training",
    "F_pred1_a1": "predicted error, 1 frame, alpha = 1 (Neyman)",
    "F_pred2_probe": "predicted error, 2 frames, alpha from probe",
    "F_meas_probe": "measured error, 2 frames, alpha from probe",
    "F_meas_train": "measured error, 2 frames, alpha from training",
}
MICRO = {"Confocal": "Confocal", "TwoPhoton": "Two-photon", "WideField": "Wide-field"}


def equivalent_saving(psnr: float, dose: float, ucurve: pd.DataFrame) -> float:
    """1 - dose / (even dose with the same PSNR), log-dose interpolation of this image's even
    imaging curve, extended linearly (in log dose) past its ends."""
    u = ucurve.sort_values("dose")
    x, y = np.log(u["dose"].to_numpy()), u["psnr"].to_numpy()
    if psnr <= y[0]:
        i = 0
    elif psnr >= y[-1]:
        i = len(y) - 2
    else:
        return float(1 - dose / np.exp(np.interp(psnr, y, x)))
    slope = (y[i + 1] - y[i]) / (x[i + 1] - x[i])
    if slope <= 0:
        return float("nan")
    return float(1 - dose / np.exp(x[i] + (psnr - y[i]) / slope))


def realized(fdf: pd.DataFrame, curves: dict, uniform: dict) -> pd.DataFrame:
    """One row per (run, condition, field of view): the forecasts, and the gain (dB) and light
    saving of every policy against even imaging at the same dose, on this image."""
    out = []
    for r in fdf.itertuples(index=False):
        c, u = curves[r.run], uniform[r.run]
        uc = u[(u["cond"] == r.cond) & (u["config"] == r.config)
                & (u["fov"].astype(str) == str(r.fov))]
        row = r._asdict()
        ends = c[(c["cond"] == r.cond) & (c["config"] == r.config)
                 & (c["fov"].astype(str) == str(r.fov))]
        ends = ends[ends["round"] == ends["round"].max()].set_index("signal")
        psnrs = {p: float(ends.loc[p, "psnr"]) for p in ("expected_reduction", "oracle",
                                                         "learned_variance") if p in ends.index}
        psnrs.update({p: getattr(r, f"psnr_{p}") for p in ("oneshot", "probe_pred", "probe_meas")})
        u_at = _uniform_at(uc, r.dose)
        for p, v in psnrs.items():
            row[f"gain_{p}"] = v - u_at
            row[f"saving_{p}"] = equivalent_saving(v, r.dose, uc)
        out.append(row)
    return pd.DataFrame(out)


def label(row) -> str:
    micro = MICRO.get(str(row["config"]).split("_")[0], str(row["config"]))
    if row["cond"] == "seen_edge":
        return f"{micro}, beyond training range"
    return f"{micro}, {'held out' if row['cond'] == 'unseen' else 'trained on'}"


def forecast_quality(rd: pd.DataFrame, target: str = "saving_expected_reduction") -> pd.DataFrame:
    """Spearman correlation of every forecast with the realized saving, over all images and
    within the held-out microscope images, and the mean forecast vs. mean realized per group."""
    rows = []
    for f in FORECASTS:
        for name, sub in (("all images", rd), ("held-out microscopes", rd[rd["cond"] == "unseen"])):
            s = sub[[f, target]].dropna()
            rho = s[f].corr(s[target], method="spearman") if len(s) > 2 else float("nan")
            rows.append({"forecast": f, "images": name, "n": len(s), "spearman": rho})
    return pd.DataFrame(rows)


def by_group(rd: pd.DataFrame, cols) -> pd.DataFrame:
    g = rd.assign(group=rd.apply(label, axis=1))
    return g.groupby("group")[list(cols)].mean().assign(n=g.groupby("group").size())


def switch_rule(rd: pd.DataFrame, forecast_col: str, policy: str, fit_on) -> dict:
    """Adapt (with `policy`) only when the forecast saving is at least tau; otherwise image
    evenly (gain 0). tau maximises the mean gain on the `fit_on` rows only."""
    fit = rd[fit_on]
    vals = np.unique(fit[forecast_col].dropna().to_numpy())
    taus = np.r_[-np.inf, (vals[1:] + vals[:-1]) / 2, np.inf]  # midpoints between fitted values
    gains = fit[f"gain_{policy}"]
    best = max(taus, key=lambda t: np.where(fit[forecast_col] >= t, gains, 0).mean())
    gain = np.where(rd[forecast_col] >= best, rd[f"gain_{policy}"], 0.0)
    return {"tau": float(best), "gain": gain, "adapted": rd[forecast_col] >= best}


def report(fdf: pd.DataFrame, read_csv=pd.read_csv) -> dict:
    """Every table of Step 27 from the per-image forecast table and the Step 20/22 results it
    points to (acq_dir). The switch threshold is fitted on familiar-microscope images only and
    reported on the held-out ones."""
    curves, uniform = {}, {}
    for run, d in fdf.groupby("run")["acq_dir"].first().items():
        curves[run], uniform[run] = read_csv(f"{d}/curves.csv"), read_csv(f"{d}/uniform.csv")
    rd = realized(fdf, curves, uniform)
    pol = [p for p in POLICIES if f"gain_{p}" in rd]
    tables = {"realized": rd}
    tables["alpha"] = fdf.groupby("run")[["alpha_train", "alpha_train_true", "alpha_probe"]].mean()
    tables["quality_er"] = forecast_quality(rd, "saving_expected_reduction")
    tables["quality_oracle"] = forecast_quality(rd, "saving_oracle")
    tables["forecast_vs_real"] = by_group(rd, [*FORECASTS, "saving_expected_reduction",
                                               "saving_oracle"])
    tables["policy_gain"] = by_group(rd, [f"gain_{p}" for p in pol])
    tables["policy_saving"] = by_group(rd, [f"saving_{p}" for p in pol])
    rows = []
    seen = rd["cond"] == "seen"
    held = rd["cond"] == "unseen"
    for f in FORECASTS:
        for p in ("oneshot", "expected_reduction"):
            sw = switch_rule(rd, f, p, seen)
            g = rd.assign(group=rd.apply(label, axis=1), sw=sw["gain"], ad=sw["adapted"])[held]
            for grp, h in g.groupby("group"):
                rows.append({"forecast": f, "policy": p, "tau": sw["tau"], "group": grp,
                             "always": h[f"gain_{p}"].mean(), "switch": h["sw"].mean(),
                             "adapted": h["ad"].mean()})
    tables["switch"] = pd.DataFrame(rows)
    return tables
