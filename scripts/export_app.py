"""Export the microscopy denoiser, six real scenes and the Step 20 numbers for the app (Step 21).

python scripts/export_app.py            # -> app/data/ ; then open or publish app/index.html
No torch needed. The folded weights are checked against the study's own PSNR before writing.
"""

import base64
import json

import _cli
import numpy as np
import pandas as pd

from udenoise import fmd
from udenoise.app_export import (
    export_scenes,
    fold_model,
    forward_numpy,
    model_json,
    read_checkpoint,
    scene_input,
)
from udenoise.config import resolve


def main() -> None:
    p = _cli.parser(__doc__, configs=("configs/fmd.yaml",))
    p.add_argument("--out", default="app/data")
    args = p.parse_args()
    cfg = _cli.load(args)
    fc, ac = cfg["fmd"], cfg["app"]
    out = resolve(args.out)
    out.mkdir(parents=True, exist_ok=True)

    model = fold_model(read_checkpoint(resolve(ac["model"])))
    entries = export_scenes(fc, ac["scenes"], out, int(ac["size"]))
    (out / "scenes.json").write_text(json.dumps({"scenes": entries}, indent=1))

    # self-check 1: folded numpy model vs the study's PyTorch PSNR on a full field of view
    per_fov = resolve("results_fmd/denoising_per_fov.csv")
    if per_fov.exists():
        sc = ac["scenes"][0]
        index = fmd.load_index(resolve(fc["cache"]))
        f = fmd.FOV.load(resolve(fc["cache"]), index, sc["config"], str(sc["fov"]),
                         int(fc["n_ref"]), int(fc["patch"]), int(fc["seed"]))
        acq = f.acquisition(int(fc["patch"]), start=1)
        x = np.stack([acq.image(), fmd.count_input(acq.count_map())], -1)
        got = fmd.psnr_from_mse(f.corrected_mse(forward_numpy(model, x)[0]))
        d = pd.read_csv(per_fov)
        want = d[(d.config == sc["config"]) & (d.fov.astype(str) == str(sc["fov"]))
                 & (d.frames == 1) & (d.method == "main")].psnr.iloc[0]
        print(f"check: folded model {got:.3f} dB vs study {want:.3f} dB")
        if abs(got - want) > 0.01:
            raise SystemExit("folded weights do not reproduce the study; not writing the model")
    (out / "model.json").write_text(json.dumps(model_json(model)))

    # self-check 2 for the browser: expected output on scene 0, one frame everywhere
    x, ref, rv = scene_input(out, entries[0], 1)
    mean, logvar = forward_numpy(model, x)
    psnr = 10 * np.log10(1 / max(float(np.mean((mean - ref) ** 2) - rv), 1e-12))
    check = {
        "scene": 0,
        "frames": 1,
        "psnr_corrected": psnr,
        "mean_f16": base64.b64encode(mean.astype("<f2").tobytes()).decode(),
        "logvar_f16": base64.b64encode(logvar.astype("<f2").tobytes()).decode(),
    }
    (out / "check.json").write_text(json.dumps(check))

    s = pd.read_csv(resolve("results_acq/summary.csv"))
    keep = ["cond", "signal", "n_fovs", "gain_vs_uniform_end", "gain_end_ci_lo", "gain_end_ci_hi",
            "beats_uniform_share", "light_saving", "selectivity"]
    (out / "findings.json").write_text(s[keep].round(4).to_json(orient="records"))
    sizes = {f.name: f.stat().st_size for f in out.iterdir()}
    print(json.dumps(sizes, indent=1))
    print(f"APP_EXPORT_OK {len(entries)} scenes, scene-0 PSNR at 1 frame {psnr:.2f} dB -> {out}")


if __name__ == "__main__":
    main()
