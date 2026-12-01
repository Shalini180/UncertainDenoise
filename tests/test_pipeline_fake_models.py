"""Evaluation + figures end to end with stand-in models (filters instead of CNNs), so the whole
analysis code is exercised even without torch. Runs in a subprocess to keep the fakes isolated."""

import json
import subprocess
import sys
from pathlib import Path

PROJ = Path(__file__).resolve().parents[1]
SCRIPT = r"""
import sys, types, time, numpy as np
from scipy import ndimage as ndi
models = types.ModuleType("udenoise.models"); infer = types.ModuleType("udenoise.infer")
class M:
    def __init__(s, sig, seed): s.sig, s.seed = sig, seed
    def flops_per_pixel(s, with_var=True): return 1000 if s.sig < 1.5 else 20000
    def n_params(s): return 1
models.get_device = lambda pref="auto": types.SimpleNamespace(type="cpu")
models.load_model = lambda p, device="cpu": M(1.0 if "light" in str(p) else 1.4, len(str(p)))
def predict(m, img, device):
    mean = ndi.gaussian_filter(img, m.sig) + 0.002 * np.random.default_rng(m.seed).standard_normal(img.shape)
    lm = ndi.uniform_filter(img, 5); var = np.maximum(ndi.uniform_filter(img * img, 5) - lm * lm, 1e-6)
    return mean.astype(np.float32), (0.2 * var).astype(np.float32)
def predict_tta(m, img, device):
    a, v = predict(m, img, device); return {"mean": a, "aleatoric": v, "tta_var": 0.5 * v}
def predict_ensemble(ms, img, device):
    ps = [predict(m, img, device) for m in ms]; mm = np.stack([p[0] for p in ps])
    return {"mean": mm.mean(0), "aleatoric": ps[0][1], "epistemic": mm.var(0) + 1e-8,
            "member0_mean": ps[0][0], "member0_var": ps[0][1]}
def timed(fn, *a, device=None):
    t = time.perf_counter(); o = fn(*a); return o, time.perf_counter() - t
infer.predict, infer.predict_tta, infer.predict_ensemble, infer.timed = predict, predict_tta, predict_ensemble, timed
sys.modules["udenoise.models"] = models; sys.modules["udenoise.infer"] = infer
from pathlib import Path
from udenoise.config import load_config
from udenoise.fit_handcrafted import fit
from udenoise.evaluate import evaluate
from udenoise.figures import make_all
root, out = Path(sys.argv[1]), Path(sys.argv[2])
cfg = load_config(str(Path(sys.argv[3]) / "configs/base.yaml"), overrides=[
    f"data.train_dir={root}/Train", "data.n_val=4",
    f"data.test_sets=[{{name: BSD68, kind: synthetic, dir: {root}/Test, sigmas: [25, 70]}}]",
    "eval.light_models=[runs/light_s0.pt, runs/light_s1.pt, runs/light_s2.pt]",
    f"eval.combiner={out}/hc/combiner.pkl", "eval.n_boot=10",
    f"eval.extra_combiners={{handcrafted_wide: {out}/hc/combiner.pkl}}",
    "eval.routers={}"])  # real router checkpoints may exist in runs/; they need real torch models
fit(cfg, out / "hc", sigmas=(25,))
evaluate(cfg, out / "results")
make_all(out / "results")
"""


def test_evaluation_pipeline(smoke_root, tmp_path):
    env = {"PYTHONPATH": str(PROJ / "src"), "PATH": "", "MPLBACKEND": "Agg", "LOKY_MAX_CPU_COUNT": "1"}
    r = subprocess.run(
        [sys.executable, "-c", SCRIPT, str(smoke_root), str(tmp_path), str(PROJ)],
        capture_output=True,
        text=True,
        env=env,
        cwd=tmp_path,
    )
    assert r.returncode == 0, r.stderr[-3000:]
    res = tmp_path / "results"
    for f in (
        "denoising.csv",
        "uncertainty.csv",
        "routing.csv",
        "routing_summary.csv",
        "sparsification.csv",
        "calibration.csv",
        "timing.csv",
        "meta.json",
        "figures/routing.png",
        "figures/ause_heatmap.png",
        "figures/calibration.png",
        "figures/routing_wide.png",
    ):
        assert (res / f).exists(), f
    assert json.loads((res / "meta.json").read_text())["K"] == 3
    import pandas as pd

    unc = pd.read_csv(res / "uncertainty.csv")
    o = unc[unc["source"] == "oracle"]["ause"]
    r_ = unc[unc["source"] == "random"]["ause"]
    assert (o < 1e-9).all() and (r_ > 0.2).all()
    assert unc[unc["source"] == "handcrafted_wide"]["ence"].notna().all()
    assert "selectivity" in pd.read_csv(res / "routing_summary.csv")
