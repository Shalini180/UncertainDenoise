"""Animated README hero: one real sample re-imaged round by round, racing even imaging.

python scripts/make_demo_gif.py      # needs app/data (scripts/export_app.py) and runs_fmd/main
No torch: uses the folded numpy model, so it runs anywhere. Writes docs/figures/demo.gif.
"""

import io
import json

import _cli
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image

from udenoise import fmd
from udenoise.app_export import fold_model, forward_numpy, read_checkpoint
from udenoise.config import resolve

INK, MUTED, GRID, BG = "#111614", "#56615b", "#e3e8e5", "#ffffff"
ADAPT, EVEN = "#00a884", "#8a948f"
GREEN = LinearSegmentedColormap.from_list(
    "g", ["#06140d", "#0c3a22", "#13643a", "#1f9153", "#46d68a", "#b8f5d0"])


def patch_means(a, p):
    h, w = a.shape
    return a[: h - h % p, : w - w % p].reshape(h // p, p, w // p, p).mean(axis=(1, 3))


def main() -> None:
    p = _cli.parser(__doc__, configs=("configs/fmd.yaml",))
    p.add_argument("--scene", type=int, default=0)
    p.add_argument("--out", default="docs/figures/demo.gif")
    p.add_argument("--width", type=int, default=1000)
    p.add_argument("--average", type=int, default=38,
                   help="light saved over all held-out samples (docs/ACQUISITION.md), for the caption")
    args = p.parse_args()
    cfg = _cli.load(args)
    data = resolve("app/data")
    e = json.loads((data / "scenes.json").read_text())["scenes"][args.scene]
    s, f = e["size"], e["frames"]
    frames = np.asarray(Image.open(data / e["frames_png"])).reshape(f, s, s).astype(np.float32) / 255
    rgb = np.asarray(Image.open(data / e["ref_png"])).astype(np.uint32)
    ref = ((rgb[..., 0] << 8) | rgb[..., 1]).astype(np.float32) / 65535
    ref_var = float(e.get("ref_var_mean", 0.0))
    model = fold_model(read_checkpoint(resolve(cfg["app"]["model"])))
    patch = int(cfg["fmd"]["patch"])

    def denoise(acq):
        x = np.stack([acq.image(), fmd.count_input(acq.count_map())], -1)
        return forward_numpy(model, x)

    def psnr(img):  # corrected for the reference's own noise, as in the study
        return float(fmd.psnr_from_mse(max(np.mean((img - ref) ** 2) - ref_var, 1e-12)))

    # Even imaging: the same number of frames everywhere.
    even = []
    for n in (1, 2, 3, 4, 6, 8, 12, 16):
        acq = fmd.Acquisition(frames, patch, start=n)
        even.append((float(n), psnr(denoise(acq)[0])))
    even = np.array(even)

    # Uncertainty-guided: re-image the quarter with the highest expected reduction, 12 rounds.
    acq = fmd.Acquisition(frames, patch, start=1)
    k = int(round(0.25 * acq.counts.size))
    states = []
    while True:
        mean, lv = denoise(acq)
        states.append((acq.dose(), psnr(mean), mean, acq.counts.copy()))
        if acq.dose() >= 4 - 1e-9:
            break
        score = patch_means(np.exp(lv), patch) / (acq.counts + 1)
        acq.acquire(fmd.top_k_mask(score, acq.counts < acq.max_frames, k), 1)

    def equivalent(q):  # even-imaging dose that reaches quality q (log-dose interpolation)
        return float(np.exp(np.interp(q, even[:, 1], np.log(even[:, 0]))))

    end_dose, end_q = states[-1][0], states[-1][1]
    eq = equivalent(end_q)
    saved = 1 - end_dose / eq
    print(f"{e['config']}/{e['fov']}: {end_q:.2f} dB at {end_dose:.2f} frames/pixel; "
          f"even imaging needs {eq:.2f} -> {100 * saved:.0f}% less light")

    vmax = np.percentile(ref, 99.7)
    show = lambda a: np.sqrt(np.clip(a / vmax, 0, 1))  # noqa: E731
    even_at = lambda d: float(np.interp(np.log(d), np.log(even[:, 0]), even[:, 1]))  # noqa: E731
    cmax = max(int(states[-1][3].max()), 2)
    ylo = even[0, 1] - 0.6
    yhi = max(even[:, 1].max(), end_q) + 0.6

    def render(i, final=False):
        dose, q, mean, counts = states[i]
        fig = plt.figure(figsize=(12.5, 4.9), facecolor=BG, dpi=80)
        gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 0.12, 1.55], wspace=0.05,
                              left=0.01, right=0.985, top=0.80, bottom=0.2)
        ax = fig.add_subplot(gs[0, 0])
        ax.imshow(show(mean), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title("Denoised image", loc="left", fontsize=13, color=INK)
        ax.axis("off")
        ax = fig.add_subplot(gs[0, 1])
        ax.imshow(fmd.patch_to_pixels(counts, patch), cmap=GREEN, vmin=1, vmax=cmax,
                  interpolation="nearest")
        ax.set_title("Where the light went", loc="left", fontsize=13, color=INK)
        ax.axis("off")

        ax = fig.add_subplot(gs[0, 3])
        ax.plot(even[:, 0], even[:, 1], "o-", color=EVEN, lw=2, ms=5, zorder=2,
                label="Even imaging: same frames everywhere")
        path = np.array([(d, v) for d, v, *_ in states[: i + 1]])
        ax.plot(path[:, 0], path[:, 1], "-", color=ADAPT, lw=2.5, zorder=3,
                label="Re-image where the model is unsure")
        ax.plot([dose], [q], "o", color=ADAPT, ms=10, mec=BG, mew=2, zorder=4)
        if final:
            ax.plot([end_dose, eq], [end_q, end_q], ls=(0, (3, 3)), color=INK, lw=1.2, zorder=1)
            ax.plot([eq], [end_q], "o", color=EVEN, ms=8, mec=BG, mew=2, zorder=4)
            ax.annotate(f"even imaging needs {eq:.1f} frames\nfor the same quality",
                        (eq, end_q), xytext=(eq / 2.1, end_q + 1.25), fontsize=11, color=INK,
                        ha="center", arrowprops=dict(arrowstyle="-", color=MUTED, lw=1))
        ax.set_xscale("log")
        ax.set_xlim(0.85, 19)
        ax.set_ylim(ylo, yhi)
        ax.set_xticks([1, 2, 4, 8, 16])
        ax.set_xticklabels(["1", "2", "4", "8", "16"])
        ax.minorticks_off()
        ax.set_xlabel("light used (frames per pixel, on average)", fontsize=11, color=MUTED)
        ax.set_ylabel("image quality (PSNR, dB)", fontsize=11, color=MUTED)
        ax.grid(color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color("#b9c2bd")
        ax.tick_params(colors=MUTED, labelsize=10)
        ax.legend(loc="lower right", frameon=False, fontsize=10.5, labelcolor=INK)

        gain = q - even_at(dose)
        head = (f"Round {i} of {len(states) - 1}   ·   {dose:.2f} frames per pixel   ·   "
                f"{'+' if gain >= 0 else '−'}{abs(gain):.2f} dB over even imaging")
        if final:
            head = (f"This sample: same quality with {100 * saved:.0f}% less light   "
                    f"(average over all test samples: {args.average}%)")
        fig.text(0.012, 0.915, head, fontsize=15, color=ADAPT if final else INK,
                 weight="bold" if final else "normal")
        fig.text(0.012, 0.03, f"Real frames of {e['sample'].lower()} on a {e['microscope'].lower()} "
                 "microscope (FMD dataset). Each round re-images the quarter of the image with the "
                 "highest predicted error ÷ (frames taken + 1).", fontsize=10, color=MUTED)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", facecolor=BG)
        plt.close(fig)
        im = Image.open(buf).convert("RGB")
        h = round(im.height * args.width / im.width)
        return im.resize((args.width, h), Image.LANCZOS)

    imgs = [render(i) for i in range(len(states))] + [render(len(states) - 1, final=True)]
    durations = [1400] + [650] * (len(states) - 2) + [1000, 4200]
    pal = imgs[-1].quantize(colors=255, method=Image.MEDIANCUT)
    q = [im.quantize(palette=pal, dither=Image.Dither.NONE) for im in imgs]
    out = resolve(args.out)
    q[0].save(out, save_all=True, append_images=q[1:], duration=durations, loop=0, optimize=True)
    imgs[-1].save(out.with_suffix(".png"))
    print(f"gif -> {args.out} ({out.stat().st_size / 1e6:.2f} MB), last frame -> .png")


if __name__ == "__main__":
    main()
