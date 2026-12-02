"""Figures from the evaluation CSVs. Each uncertainty source keeps one fixed colour everywhere
(validated categorical palette, fixed order); random and oracle are neutral references."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

COLORS = {
    "aleatoric": "#257de0",
    "ensemble_total": "#f47230",
    "ensemble_epistemic": "#00b894",
    "tta": "#f2a600",
    "handcrafted": "#ee7fac",
    "U3_disagreement": "#008a17",
    "gain_router": "#6a4ce2",
    "gain_router_nounc": "#ec4647",
    "random": "#9a9a9a",
    "oracle": "#191919",
}
LABELS = {
    "aleatoric": "Learned variance (free)",
    "ensemble_total": "Ensemble, total",
    "ensemble_epistemic": "Ensemble, epistemic",
    "tta": "Test-time augmentation",
    "handcrafted": "Handcrafted (paper) + combiner",
    "U3_disagreement": "Handcrafted U3 only",
    "U1_spatial": "Handcrafted U1 only",
    "U6_texture": "Handcrafted U6 only",
    "gain_router": "Gain router (learned)",
    "gain_router_nounc": "Gain router, no uncertainty input",
    "handcrafted_wide": "Handcrafted + combiner fitted up to σ=70 (diagnostic)",
    "gain_router_nounc_wide": "Gain router trained up to σ=75 (diagnostic)",
    "random": "Random",
    "oracle": "Oracle (true error)",
}
ROUTER_FOCUS = ["aleatoric", "handcrafted", "gain_router", "gain_router_nounc", "random", "oracle"]
WIDE_CONDS = [
    ("BSD68", "sigma25"),
    ("BSD68", "sigma50"),
    ("BSD68", "sigma70"),
    ("Set12", "sigma70"),
]
WIDE_FOCUS = [
    "aleatoric",
    "handcrafted",
    "handcrafted_wide",
    "gain_router_nounc",
    "gain_router_nounc_wide",
    "random",
    "oracle",
]
ORDER = [
    "aleatoric",
    "ensemble_total",
    "ensemble_epistemic",
    "tta",
    "handcrafted",
    "handcrafted_wide",
    "U3_disagreement",
    "random",
    "oracle",
]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
SEQ = LinearSegmentedColormap.from_list(
    "blues", ["#cce3fd", "#6aabf1", "#257de0", "#1757ac", "#0e3d7e"]
)


def _style(ax, title: str = "") -> None:
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=8.5)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    if title:
        ax.set_title(title, fontsize=10, loc="left", color=TEXT)


def _legend_below(fig, ax) -> None:
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8, frameon=False)


METRIC_NAMES = {
    "ause": "AUSE",
    "spearman_patch": "Spearman (32x32 patches)",
    "spearman_px": "Spearman (pixels)",
    "ence": "ENCE",
    "nll": "NLL",
}


def _line(ax, x, y, src):
    # a "_wide" variant (trained on a wider noise range) keeps its base entity's hue, dotted
    base = src.removesuffix("_wide")
    ls = "--" if src in ("random", "oracle") else (":" if src != base else "-")
    ax.plot(
        x,
        y,
        ls,
        color=COLORS.get(base, TEXT2),
        linewidth=2 if src not in ("random", "oracle") else 1.5,
        label=LABELS.get(src, src),
    )


PREFERRED = [
    ("BSD68", "sigma25"),
    ("BSD68", "sigma50"),
    ("BSD68", "sigma70"),
    ("PolyU", "real"),
    ("Phone", "real"),
    ("SIDD", "real"),
]


def _conditions(df: pd.DataFrame, limit: int = 4) -> list[tuple[str, str]]:
    """Up to `limit` panels: in-range, harder, out-of-range and real noise when available."""
    have = list(dict.fromkeys(zip(df["set"], df["cond"], strict=True)))
    pick = [c for c in PREFERRED if c in have]
    pick += [c for c in have if c not in pick]
    return pick[:limit]


def routing_figure(
    route: pd.DataFrame,
    meta: dict,
    path: Path,
    conds=None,
    sources=None,
    title: str = "Where to spend the heavy network: quality vs. compute",
) -> None:
    conds = conds or _conditions(route)
    sources = sources or ORDER
    fig, axes = plt.subplots(1, len(conds), figsize=(4.2 * len(conds), 3.6), squeeze=False)
    for ax, (s, c) in zip(axes[0], conds, strict=True):
        g = route[(route["set"] == s) & (route["cond"] == c)]
        for src in sources:
            d = g[g["source"] == src].sort_values("fraction")
            if len(d):
                _line(ax, d["gflops_per_mpix"], d["psnr"], src)
        _style(ax, f"{s} · {c}")
        ax.set_xlabel("GFLOPs per megapixel (incl. cost of the signal)", fontsize=8.5, color=TEXT2)
        ax.set_ylabel("PSNR (dB)", fontsize=8.5, color=TEXT2)
    _legend_below(fig, axes[0][0])
    fig.suptitle(
        title,
        x=0.01,
        ha="left",
        fontsize=11,
        color=TEXT,
    )
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def sparsification_figure(sp: pd.DataFrame, path: Path, conds=None) -> None:
    conds = conds or _conditions(sp)
    fig, axes = plt.subplots(1, len(conds), figsize=(4.2 * len(conds), 3.6), squeeze=False)
    for ax, (s, c) in zip(axes[0], conds, strict=True):
        g = sp[(sp["set"] == s) & (sp["cond"] == c)]
        for src in [*ORDER, "oracle_curve"]:
            d = g[g["source"] == src].sort_values("fraction")
            if len(d) and src != "oracle":
                _line(ax, d["fraction"], d["rmse"], "oracle" if src == "oracle_curve" else src)
        _style(ax, f"{s} · {c}")
        ax.set_xlabel("fraction of most-uncertain pixels removed", fontsize=8.5, color=TEXT2)
        ax.set_ylabel("RMSE of the rest (normalised)", fontsize=8.5, color=TEXT2)
    _legend_below(fig, axes[0][0])
    fig.suptitle(
        "Sparsification: closer to the oracle = uncertainty ranks errors better",
        x=0.01,
        ha="left",
        fontsize=11,
        color=TEXT,
    )
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def heatmap(unc: pd.DataFrame, metric: str, path: Path, lower_better: bool) -> None:
    srcs = [s for s in ORDER if s in set(unc["source"])]
    unc = unc.assign(condition=unc["set"] + " " + unc["cond"])
    wide = unc.pivot_table(index="source", columns="condition", values=metric, sort=False).loc[srcs]
    fig, ax = plt.subplots(figsize=(0.95 * wide.shape[1] + 3.2, 0.42 * wide.shape[0] + 1.6))
    vals = wide.to_numpy(float)
    im = ax.imshow(vals, cmap=SEQ.reversed() if lower_better else SEQ, aspect="auto")
    ax.set_xticks(range(wide.shape[1]), wide.columns, rotation=35, ha="right", fontsize=8.5)
    ax.set_yticks(range(wide.shape[0]), [LABELS.get(s, s) for s in wide.index], fontsize=8.5)
    lo, hi = np.nanmin(vals), np.nanmax(vals)
    for (i, j), v in np.ndenumerate(vals):
        if not np.isnan(v):
            dark = (v - lo) / (hi - lo + 1e-12) > 0.55
            dark = (not dark) if lower_better else dark
            ax.text(
                j,
                i,
                f"{v:.2f}",
                ha="center",
                va="center",
                fontsize=7.5,
                color="white" if dark else TEXT,
            )
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.03)
    name = METRIC_NAMES.get(metric, metric)
    cb.set_label(f"{name} ({'lower' if lower_better else 'higher'} is better)", fontsize=8.5)
    ax.set_title(f"{name} by uncertainty source and test condition", fontsize=10, loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def calibration_figure(cal: pd.DataFrame, path: Path, conds=None) -> None:
    conds = conds or _conditions(cal)
    fig, axes = plt.subplots(1, len(conds), figsize=(3.6 * len(conds), 3.5), squeeze=False)
    for ax, (s, c) in zip(axes[0], conds, strict=True):
        g = cal[(cal["set"] == s) & (cal["cond"] == c)]
        lim = [
            g[["pred_std", "obs_rmse"]].min().min() * 255,
            g[["pred_std", "obs_rmse"]].max().max() * 255,
        ]
        ax.plot(lim, lim, "--", color=TEXT2, linewidth=1, label="perfect calibration")
        for src in ("aleatoric", "ensemble_total", "handcrafted"):
            d = g[g["source"] == src]
            if len(d):
                ax.plot(
                    d["pred_std"] * 255,
                    d["obs_rmse"] * 255,
                    "o-",
                    color=COLORS[src],
                    markersize=4,
                    linewidth=1.5,
                    label=LABELS[src],
                )
        ax.set_xscale("log")
        ax.set_yscale("log")
        _style(ax, f"{s} · {c}")
        ax.set_xlabel("predicted error std (0-255)", fontsize=8.5, color=TEXT2)
        ax.set_ylabel("observed RMSE (0-255)", fontsize=8.5, color=TEXT2)
    axes[0][0].legend(fontsize=7.5, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def example_figure(npz_path: Path, path: Path) -> None:
    d = np.load(npz_path)
    err = np.abs(d["light"] - d["clean"])
    panels = [
        ("Noisy input", d["noisy"], "gray"),
        ("Light CNN output", d["light"], "gray"),
        ("True |error|", err, "magma"),
        ("Learned variance", d["u_aleatoric"], "magma"),
        ("Ensemble total", d["u_ensemble_total"], "magma"),
        ("Handcrafted + combiner", d["u_handcrafted"], "magma"),
    ]
    fig, axes = plt.subplots(1, len(panels), figsize=(2.6 * len(panels), 2.9))
    vmax = np.percentile(err, 99)
    for ax, (title, img, cmap) in zip(axes, panels, strict=True):
        if cmap == "gray":
            ax.imshow(np.clip(img, 0, 1), cmap="gray", vmin=0, vmax=1)
        else:
            scale = vmax / (np.percentile(img, 99) + 1e-12) if title != "True |error|" else 1.0
            ax.imshow(img * scale, cmap=cmap, vmin=0, vmax=vmax)
        ax.set_title(title, fontsize=9)
        ax.axis("off")
    fig.suptitle(npz_path.stem.replace("_", " · ", 2), x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


EXAMPLE_CONDS = [
    ("BSD68", "sigma25"),
    ("BSD68", "sigma70"),
    ("BSD68", "sigma90"),
    ("PolyU", "real"),
    ("Phone", "real"),
    ("SIDD", "real"),
]


def pick_examples(npzs, limit: int = 6) -> list[Path]:
    """One example per condition (files are named <set>_<cond>_<image>.npz), preferring
    in-range, out-of-range and real noise over more images of the same condition."""
    first: dict[tuple[str, str], Path] = {}
    for f in sorted(npzs):
        set_name, cond = f.stem.split("_", 2)[:2]
        first.setdefault((set_name, cond), f)
    pick = [first[c] for c in EXAMPLE_CONDS if c in first]
    pick += [f for f in first.values() if f not in pick]
    return pick[:limit]


EDGE_SOURCES = ["aleatoric", "handcrafted", "gain_router_nounc"]


def edge_figure(
    runs: dict[str, tuple[Path, float]],
    path: Path,
    sets=("BSD68", "Set12"),
    sources=EDGE_SOURCES,
) -> None:
    """Routing selectivity against test noise level for runs trained on different ranges.
    `runs` maps a label to (results directory, top of that run's training σ range). The first
    run is drawn solid and the second dotted; a vertical line marks each run's training edge."""
    styles = ["-", ":", "--"]
    fig, axes = plt.subplots(1, len(sets), figsize=(4.8 * len(sets), 3.8), squeeze=False)
    for ax, s in zip(axes[0], sets, strict=True):
        for i, (label, (res, edge)) in enumerate(runs.items()):
            df = pd.read_csv(Path(res) / "routing_summary.csv")
            g = df[(df["set"] == s) & df["cond"].str.startswith("sigma")].copy()
            g["sigma"] = g["cond"].str.removeprefix("sigma").astype(float)
            for src in sources:
                d = g[g["source"] == src].sort_values("sigma")
                if len(d):
                    ax.plot(
                        d["sigma"],
                        d["selectivity"],
                        styles[i % 3],
                        marker="o",
                        markersize=5,
                        linewidth=2,
                        color=COLORS.get(src, TEXT2),
                        label=f"{LABELS.get(src, src)}, {label}",
                    )
            ax.axvline(edge, color=TEXT2, linewidth=1, linestyle=styles[i % 3])
            ax.text(
                edge,
                0.98,
                f" {label}",
                transform=ax.get_xaxis_transform(),
                va="top",
                fontsize=7.5,
                color=TEXT2,
            )
        ax.axhline(0, color=TEXT2, linewidth=1)
        _style(ax, s)
        ax.set_xlabel("test noise σ", fontsize=8.5, color=TEXT2)
        ax.set_ylabel("selectivity at 25%\n(0 = random, 1 = oracle)", fontsize=8.5, color=TEXT2)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=7.5, frameon=False)
    fig.suptitle(
        "Routing works inside the training range and fades past its edge",
        x=0.01,
        ha="left",
        fontsize=11,
        color=TEXT,
    )
    fig.tight_layout(rect=(0, 0.16, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def training_figure(run_dirs: list[Path], path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.3))
    for i, rd in enumerate(run_dirs):
        log = rd / "log.jsonl"
        if not log.exists():
            continue
        df = pd.read_json(log, lines=True)
        if "val_psnr_s25" not in df:  # e.g. router runs log different metrics
            continue
        col = list(COLORS.values())[i % 5]
        axes[0].plot(df["step"], df["val_psnr_s25"], color=col, linewidth=2, label=rd.name)
        axes[1].plot(df["step"], df["val_nll_s25"], color=col, linewidth=2, label=rd.name)
    _style(axes[0], "Validation PSNR, σ = 25")
    _style(axes[1], "Validation NLL, σ = 25 (lower is better)")
    for ax in axes:
        ax.set_xlabel("iteration", fontsize=8.5, color=TEXT2)
    axes[0].legend(fontsize=7.5, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def make_all(results: Path, runs: Path | None = None) -> list[Path]:
    figs = results / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    made = []
    import json

    meta = json.loads((results / "meta.json").read_text())
    route = pd.read_csv(results / "routing.csv")
    unc = pd.read_csv(results / "uncertainty.csv")
    for name, fn in (
        ("routing.png", lambda p: routing_figure(route, meta, p)),
        (
            "sparsification.png",
            lambda p: sparsification_figure(pd.read_csv(results / "sparsification.csv"), p),
        ),
        ("ause_heatmap.png", lambda p: heatmap(unc, "ause", p, True)),
        ("spearman_patch_heatmap.png", lambda p: heatmap(unc, "spearman_patch", p, False)),
        (
            "calibration.png",
            lambda p: calibration_figure(pd.read_csv(results / "calibration.csv"), p),
        ),
    ):
        fn(figs / name)
        made.append(figs / name)
    if set(route["source"]) & {"gain_router", "gain_router_nounc"}:
        routing_figure(
            route,
            meta,
            figs / "routing_router.png",
            sources=ROUTER_FOCUS,
            title="Routing by learned gain vs. by uncertainty",
        )
        made.append(figs / "routing_router.png")
    if set(route["source"]) & {"handcrafted_wide", "gain_router_nounc_wide"}:
        routing_figure(
            route,
            meta,
            figs / "routing_wide.png",
            conds=[
                c for c in WIDE_CONDS if ((route["set"] == c[0]) & (route["cond"] == c[1])).any()
            ]
            or None,
            sources=WIDE_FOCUS,
            title="Does seeing stronger noise in training restore routing? (dotted = wide range)",
        )
        made.append(figs / "routing_wide.png")
    for npz in pick_examples((results / "examples").glob("*.npz")):
        example_figure(npz, figs / f"example_{npz.stem}.png")
        made.append(figs / f"example_{npz.stem}.png")
    if runs is not None:
        dirs = sorted(d for d in runs.iterdir() if (d / "log.jsonl").exists())
        if dirs:
            training_figure(dirs, figs / "training.png")
            made.append(figs / "training.png")
    return made


# ---------------------------------------------------------------- Part 2: where to spend the light

ACQ_COLORS = {
    "learned_variance": "#257de0",
    "expected_reduction": "#00b894",
    "U1": "#ee7fac",
    "intensity": "#f2a600",
    "gain_net": "#6a4ce2",
    "random": "#9a9a9a",
    "oracle": "#191919",
}
ACQ_LABELS = {
    "learned_variance": "Learned variance",
    "expected_reduction": "Expected reduction (variance / (frames+1))",
    "U1": "U1, handcrafted (paper)",
    "intensity": "Brightness (Ye et al. baseline)",
    "gain_net": "Gain network (learned)",
    "random": "Random",
    "oracle": "Oracle (true gain)",
}
COND_TITLES = {
    "seen": "Familiar microscopes",
    "unseen": "Unseen wide-field microscope",
    "seen_edge": "Familiar, 1 frame beyond training",
}


def acquisition_figure(curves: pd.DataFrame, uniform: pd.DataFrame, path: Path) -> None:
    """PSNR gain over imaging every patch uniformly at the same light dose, per round."""
    conds = list(dict.fromkeys(curves["cond"]))
    fig, axes = plt.subplots(1, len(conds), figsize=(4.6 * len(conds), 3.8), squeeze=False)
    for ax, cond in zip(axes[0], conds, strict=True):
        c, u = curves[curves["cond"] == cond], uniform[uniform["cond"] == cond]
        diffs = []
        for (config, fov), h in c.groupby(["config", "fov"]):
            uf = u[(u["config"] == config) & (u["fov"] == fov)].sort_values("dose")
            ref = np.interp(np.log(h["dose"]), np.log(uf["dose"]), uf["psnr"])
            diffs.append(h.assign(gain=h["psnr"].to_numpy() - ref))
        d = pd.concat(diffs).groupby(["signal", "round"])[["dose", "gain"]].mean().reset_index()
        for sig in ACQ_COLORS:
            g = d[d["signal"] == sig].sort_values("round")
            if len(g):
                ls = "--" if sig in ("random", "oracle") else "-"
                ax.plot(g["dose"], g["gain"], ls, color=ACQ_COLORS[sig], linewidth=2,
                        label=ACQ_LABELS[sig])
        ax.axhline(0, color=TEXT2, linewidth=1)
        _style(ax, COND_TITLES.get(cond, cond))
        ax.set_xlabel("light dose (frames per pixel, on average)", fontsize=8.5, color=TEXT2)
        ax.set_ylabel("PSNR vs uniform imaging (dB)", fontsize=8.5, color=TEXT2)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8, frameon=False)
    fig.suptitle("Re-imaging the chosen 25% of patches each round, vs. spreading the light evenly",
                 x=0.01, ha="left", fontsize=11, color=TEXT)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def selectivity_figure(summary: pd.DataFrame, path: Path) -> None:
    """Selectivity per signal and condition with 95% bootstrap intervals (0 random, 1 oracle)."""
    conds = list(dict.fromkeys(summary["cond"]))
    sigs = [s for s in ACQ_COLORS if s not in ("random", "oracle") and s in set(summary["signal"])]
    fig, axes = plt.subplots(1, len(conds), figsize=(4.0 * len(conds), 3.2), squeeze=False,
                             sharey=True)
    for ax, cond in zip(axes[0], conds, strict=True):
        s = summary[summary["cond"] == cond].set_index("signal")
        for i, sig in enumerate(sigs):
            if sig not in s.index:
                continue
            r = s.loc[sig]
            sel = r["selectivity"]
            err = [[sel - r["selectivity_ci_lo"]], [r["selectivity_ci_hi"] - sel]]
            ax.barh(i, r["selectivity"], color=ACQ_COLORS[sig], height=0.6)
            ax.errorbar(r["selectivity"], i, xerr=err, color=TEXT, capsize=3, linewidth=1)
        ax.set_yticks(range(len(sigs)), [ACQ_LABELS[s].split(" (")[0] for s in sigs], fontsize=8.5)
        ax.invert_yaxis()
        ax.axvline(0, color=TEXT2, linewidth=1)
        ax.axvline(1, color=TEXT2, linewidth=1, linestyle="--")
        _style(ax, COND_TITLES.get(cond, cond))
        ax.set_xlabel("selectivity (0 = random, 1 = oracle)", fontsize=8.5, color=TEXT2)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def light_map_figure(examples: Path, cond: str, path: Path) -> None:
    """Where each signal spent its light on one field of view: frames per patch at the end."""
    d = np.load(examples)
    sigs = [s for s in ("oracle", "expected_reduction", "learned_variance", "gain_net", "U1",
                        "intensity", "random") if f"{cond}__{s}" in d]
    ref = d[f"{cond}__reference"]
    vmax = max(int(d[f"{cond}__{s}"].max()) for s in sigs)
    fig, axes = plt.subplots(1, len(sigs) + 1, figsize=(2.3 * (len(sigs) + 1), 2.8))
    axes[0].imshow(ref, cmap="gray", vmin=0, vmax=np.percentile(ref, 99.5))
    axes[0].set_title("Reference", fontsize=9)
    for ax, sig in zip(axes[1:], sigs, strict=True):
        im = ax.imshow(d[f"{cond}__{sig}"], cmap=SEQ, vmin=1, vmax=vmax)
        ax.set_title(ACQ_LABELS[sig].split(" (")[0], fontsize=9)
    for ax in axes:
        ax.axis("off")
    fig.subplots_adjust(left=0.01, right=0.95, top=0.82, bottom=0.02, wspace=0.06)
    cb = fig.colorbar(im, cax=fig.add_axes((0.96, 0.12, 0.008, 0.62)))
    cb.set_label("frames", fontsize=8)
    fig.suptitle(f"Where the light went: {d[f'{cond}__name']}", x=0.01, ha="left", fontsize=10)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def acquisition_figures(results: Path) -> list[Path]:
    figs = results / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    curves = pd.read_csv(results / "curves.csv")
    uniform = pd.read_csv(results / "uniform.csv")
    summary = pd.read_csv(results / "summary.csv")
    made = [figs / "acquisition.png", figs / "selectivity.png"]
    acquisition_figure(curves, uniform, made[0])
    selectivity_figure(summary, made[1])
    for cond in dict.fromkeys(curves["cond"]):
        p = figs / f"light_map_{cond}.png"
        light_map_figure(results / "examples.npz", cond, p)
        made.append(p)
    return made


def lomo_figure(runs: pd.DataFrame, path: Path) -> None:
    """Gain over uniform imaging at 4x per signal, for each held-out microscope: filled markers
    on familiar microscopes, open markers on the held-out one, one marker per training seed."""
    from .lomo import FOLD_TITLES

    folds = list(dict.fromkeys(runs["fold"]))
    sigs = [s for s in ACQ_COLORS if s in set(runs["signal"])]
    fig, axes = plt.subplots(1, len(folds), figsize=(4.6 * len(folds), 3.9), squeeze=False,
                             sharey=True)
    for ax, fold in zip(axes[0], folds, strict=True):
        f = runs[runs["fold"] == fold]
        for i, sig in enumerate(sigs):
            for dx, cond, filled in ((-0.17, "seen", True), (0.17, "unseen", False)):
                v = f[(f["signal"] == sig) & (f["cond"] == cond)]["gain_vs_uniform_end"]
                if not len(v):
                    continue
                col = ACQ_COLORS[sig]
                ax.scatter([i + dx] * len(v), v, s=26, color=col if filled else "none",
                           edgecolors=col, linewidths=1.5, zorder=3)
                ax.plot([i + dx - 0.12, i + dx + 0.12], [v.mean()] * 2, color=col, linewidth=2.5)
        ax.axhline(0, color=TEXT2, linewidth=1)
        ax.set_xticks(range(len(sigs)), [ACQ_LABELS[s].split(" (")[0].split(",")[0] for s in sigs],
                      rotation=30, ha="right", fontsize=8.5)
        _style(ax, FOLD_TITLES.get(fold, fold))
        ax.set_ylabel("PSNR vs uniform imaging at 4x (dB)", fontsize=8.5, color=TEXT2)
    handles = [
        plt.Line2D([], [], marker="o", linestyle="", color=TEXT2, label="familiar microscopes"),
        plt.Line2D([], [], marker="o", linestyle="", markerfacecolor="none", color=TEXT2,
                   label="held-out microscope"),
        plt.Line2D([], [], color=TEXT2, linewidth=2.5, label="mean over seeds"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=8.5, frameon=False)
    fig.suptitle("Does adaptive re-imaging survive a new microscope? One marker per training seed",
                 x=0.01, ha="left", fontsize=11, color=TEXT)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)
