"""Front-page figure for the README: one real sample through the pipeline, and the headline.

python scripts/make_teaser.py      # needs app/data (scripts/export_app.py) and results_acq/
No torch: uses the folded numpy model, so it runs anywhere.
"""

import json

import _cli
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image

from udenoise import fmd
from udenoise.app_export import fold_model, forward_numpy, read_checkpoint
from udenoise.config import resolve

MAGMA = LinearSegmentedColormap.from_list(
    "m", ["#000004", "#2c115f", "#721f81", "#b73779", "#f1605d", "#feb078", "#fcfdbf"])
GREEN = LinearSegmentedColormap.from_list(
    "g", ["#06140d", "#0c3a22", "#13643a", "#1f9153", "#46d68a", "#b8f5d0"])
def patch_means(a, p):
    h, w = a.shape
    return a[: h - h % p, : w - w % p].reshape(h // p, p, w // p, p).mean(axis=(1, 3))


RULES = [("expected_reduction", "Expected reduction", "#00b894"),
         ("learned_variance", "Learned uncertainty", "#257de0"),
         ("U1", "U1 (the paper)", "#ee7fac"),
         ("intensity", "Brightness", "#f2a600"),
         ("random", "Random", "#9a9a9a")]


def main() -> None:
    p = _cli.parser(__doc__, configs=("configs/fmd.yaml",))
    p.add_argument("--scene", type=int, default=0)
    p.add_argument("--out", default="docs/figures/teaser.png")
    args = p.parse_args()
    cfg = _cli.load(args)
    data = resolve("app/data")
    e = json.loads((data / "scenes.json").read_text())["scenes"][args.scene]
    s, f = e["size"], e["frames"]
    frames = np.asarray(Image.open(data / e["frames_png"])).reshape(f, s, s)
    frames = frames.astype(np.float32) / 255
    rgb = np.asarray(Image.open(data / e["ref_png"])).astype(np.uint32)
    ref = ((rgb[..., 0] << 8) | rgb[..., 1]).astype(np.float32) / 65535
    model = fold_model(read_checkpoint(resolve(cfg["app"]["model"])))
    patch = int(cfg["fmd"]["patch"])

    acq = fmd.Acquisition(frames, patch, start=1)

    def run():
        x = np.stack([acq.image(), fmd.count_input(acq.count_map())], -1)
        return forward_numpy(model, x)

    noisy = acq.image()
    mean0, lv0 = run()
    k = int(round(0.25 * acq.counts.size))
    mean, lv = mean0, lv0
    while acq.dose() < 4 - 1e-9:  # re-image by expected reduction, as in the study and the app
        score = patch_means(np.exp(lv), patch) / (acq.counts + 1)
        acq.acquire(fmd.top_k_mask(score, acq.counts < acq.max_frames, k), 1)
        mean, lv = run()
    print(f"scene {e['config']}/{e['fov']}: dose {acq.dose():.2f}")

    vmax = np.percentile(ref, 99.7)
    gray = dict(cmap="gray", vmin=0, vmax=1)
    show = lambda a: np.sqrt(np.clip(a / vmax, 0, 1))  # noqa: E731

    fig = plt.figure(figsize=(15, 4.6), facecolor="white")
    gs = fig.add_gridspec(1, 6, width_ratios=[1, 1, 1, 1, 0.18, 1.55], wspace=0.06)
    panels = [
        (show(noisy), gray, "One noisy frame"),
        (show(mean0), gray, "Denoised (CNN)"),
        (np.exp(lv0 / 2), dict(cmap=MAGMA, vmin=0, vmax=np.percentile(np.exp(lv0 / 2), 99)),
         "Where not to trust it"),
        (fmd.patch_to_pixels(acq.counts, patch), dict(cmap=GREEN, vmin=1, vmax=acq.counts.max()),
         "Where the next light went"),
    ]
    for i, (img, kw, title) in enumerate(panels):
        ax = fig.add_subplot(gs[0, i])
        ax.imshow(img, interpolation="nearest", **kw)
        ax.set_title(title, fontsize=12, loc="left", color="#111614")
        ax.axis("off")
    fig.text(0.125, 0.06, f"Real confocal frames (FMD). Re-imaging by expected reduction, "
             f"1 to 4 frames per pixel; brightest green = {acq.counts.max()} frames.",
             fontsize=10, color="#56615b")

    s_ = pd.read_csv(resolve("results_acq/summary.csv"))
    ax = fig.add_subplot(gs[0, 5])
    lo = -45
    for j, (sig, label, col) in enumerate(RULES):
        ax.text(lo - 16, j - 0.5, label, fontsize=10.5, color="#111614", va="center")
        for dy, cond, alpha in ((-0.2, "seen", 1.0), (0.1, "unseen", 0.45)):
            v = 100 * float(s_[(s_.cond == cond) & (s_.signal == sig)].light_saving.iloc[0])
            ax.barh(j + dy, max(v, lo), height=0.28, color=col, alpha=alpha)
            txt = (f"{round(v):d}%" if round(v) else "0%").replace("-", "−")
            ax.text(max(v, lo) + (1 if v >= 0 else -1), j + dy, txt, va="center",
                    ha="left" if v >= 0 else "right", fontsize=9.5,
                    color="#111614" if v >= lo else "#a6531c")
    ax.set_yticks([])
    ax.set_ylim(len(RULES) - 0.6, -0.75)
    ax.axvline(0, color="#56615b", linewidth=1)
    ax.set_xlim(lo - 18, 62)
    ax.set_xlabel("light saved for the same image quality (%)", fontsize=10, color="#56615b")
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_title("Familiar microscopes (solid) vs. an unseen wide-field one (faded)", fontsize=12, loc="left",
                 color="#111614")
    fig.savefig(resolve(args.out), dpi=150, bbox_inches="tight")
    print(f"figure -> {args.out}")


if __name__ == "__main__":
    main()
