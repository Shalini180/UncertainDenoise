"""Part 2 torch pieces: two-channel denoiser and a tiny end-to-end FMD train + evaluate run."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from test_fmd import fake_fmd  # noqa: E402, F401  (fixture)
from udenoise import fmd  # noqa: E402
from udenoise.models import DnCNNU, load_model, save_model  # noqa: E402


def test_two_channel_model_and_old_checkpoints(tmp_path):
    m = DnCNNU(depth=4, width=8, in_channels=2).eval()
    x = torch.rand(2, 2, 32, 32)
    mean, logvar = m(x)
    assert mean.shape == logvar.shape == (2, 1, 32, 32)
    save_model(m, tmp_path / "m.pt")
    assert torch.allclose(load_model(tmp_path / "m.pt")(x)[0], mean, atol=1e-6)
    old = DnCNNU(depth=4, width=8)
    ckpt = {"state_dict": old.state_dict(), "hparams": {k: v for k, v in old.hparams.items()
                                                        if k != "in_channels"}}
    torch.save(ckpt, tmp_path / "old.pt")  # checkpoints from before Part 2 have no in_channels
    assert load_model(tmp_path / "old.pt").hparams["in_channels"] == 1
    with pytest.raises(ValueError):
        DnCNNU(channels=2, in_channels=1)


def test_fmd_train_and_evaluate_end_to_end(fake_fmd, tmp_path):
    from udenoise.fmd_eval import evaluate_fmd
    from udenoise.fmd_train import FMDCrops, load_fovs, split_pairs, train_fmd

    fmd.build_cache(fake_fmd, tmp_path / "cache")
    cfg = {
        "fmd": {
            "cache": str(tmp_path / "cache"),
            "n_ref": 4,
            "patch": 16,
            "seed": 0,
            "test_fovs": ["19"],
            "val_fovs": ["2"],
            "train_configs": ["Confocal_*", "TwoPhoton_*"],
            "shift_configs": ["WideField_*"],
        },
        "fmd_model": {"depth": 3, "width": 8},
        "fmd_train": {
            "seed": 0,
            "device": "cpu",
            "count_range": [1, 4],
            "crop": 32,
            "batch": 2,
            "iters": 3,
            "lr": 1e-3,
            "loss": "mse+nll",
            "val_every": 3,
            "val_counts": [1, 2],
            "num_workers": 0,
        },
        "fmd_eval": {"device": "cpu", "counts": [1, 2, 99], "nlm": False, "models": {}},
    }
    assert split_pairs(cfg["fmd"], "train") == [("Confocal_FISH", "1"), ("TwoPhoton_MICE", "1")]
    assert len(split_pairs(cfg["fmd"], "shift")) == 3
    x, y = FMDCrops(load_fovs(cfg["fmd"], [("Confocal_FISH", "1")]), 32, 16, (1, 4), 1)[0]
    assert x.shape == (2, 32, 32) and y.shape == (1, 32, 32)
    summary = train_fmd(cfg, tmp_path / "runs" / "main")
    assert np.isfinite(summary["best_val_psnr_n1"])
    res = evaluate_fmd(cfg, tmp_path / "res", {"main": str(tmp_path / "runs/main/final.pt")})
    d = res["denoising"]
    assert set(d["cond"]) == {"seen", "unseen"} and set(d["frames"]) == {1, 2}  # 99 > pool: skipped
    assert set(d["method"]) == {"noisy", "main"} and np.isfinite(d["psnr"]).all()
    u = res["uncertainty"]
    assert set(u["source"]) == {"learned_variance", "U1"}
    for f in ("denoising.csv", "uncertainty.csv", "denoising_per_fov.csv", "meta.json"):
        assert (tmp_path / "res" / f).exists()


def test_acquisition_study_end_to_end(fake_fmd, tmp_path):
    import pandas as pd

    from udenoise.figures import acquisition_figures
    from udenoise.fmd_acq import run_study, train_gain_net
    from udenoise.fmd_train import train_fmd

    fmd.build_cache(fake_fmd, tmp_path / "cache")
    main = str(tmp_path / "runs" / "main" / "final.pt")
    cfg = {
        "fmd": {"cache": str(tmp_path / "cache"), "n_ref": 4, "patch": 16, "seed": 0,
                "test_fovs": ["19"], "val_fovs": ["2"],
                "train_configs": ["Confocal_*", "TwoPhoton_*"], "shift_configs": ["WideField_*"]},
        "fmd_model": {"depth": 3, "width": 8},
        "fmd_train": {"seed": 0, "device": "cpu", "count_range": [1, 4], "crop": 32, "batch": 2,
                      "iters": 2, "lr": 1e-3, "loss": "mse+nll", "val_every": 2,
                      "val_counts": [1], "num_workers": 0},
        "fmd_eval": {"models": {"main": main, "edge": main}},
        "fmd_gain": {"denoiser": main, "device": "cpu", "crop": 32, "batch": 2, "iters": 2,
                     "lr": 1e-3, "count_range": [1, 4], "val_every": 2},
        "fmd_acq": {"device": "cpu", "rounds": 2, "frac": 0.25, "uniform_counts": [1, 2, 4],
                    "n_boot": 10,
                    "signals": ["learned_variance", "expected_reduction", "U1", "intensity",
                                "gain_net", "random", "oracle"],
                    "gain_net": str(tmp_path / "runs" / "gain" / "best.pt"),
                    "gain_net_for": "main",
                    "conditions": [{"name": "seen", "split": "test", "model": "main"},
                                   {"name": "unseen", "split": "shift", "model": "main",
                                    "max_fovs": 2},
                                   {"name": "seen_edge", "split": "test", "model": "edge"}]},
    }
    train_fmd(cfg, tmp_path / "runs" / "main")
    train_gain_net(cfg, tmp_path / "runs" / "gain")
    res = run_study(cfg, tmp_path / "res")
    c, s = res["curves"], res["summary"]
    assert set(c["cond"]) == {"seen", "unseen", "seen_edge"}
    assert "gain_net" not in set(c[c["cond"] == "seen_edge"]["signal"])  # trained for "main"
    assert len(c[(c["cond"] == "unseen")].groupby(["config", "fov"])) == 2
    end = c[c["round"] == 2]
    assert np.allclose(end["dose"], 1.5)  # 16 patches, 4 re-imaged per round, 2 rounds
    orc = s.set_index(["cond", "signal"]).loc[("seen", "oracle")]
    assert orc["selectivity"] == pytest.approx(1.0)
    assert len(s) == 7 + 7 + 6 and pd.notna(s["psnr_end"]).all()
    for f in acquisition_figures(tmp_path / "res"):
        assert f.stat().st_size > 10_000


def test_app_export_matches_torch(tmp_path):
    """The browser app's weights: read the checkpoint without torch, fold batch norm, and the
    numpy forward pass must reproduce the PyTorch model."""
    from udenoise.app_export import fold_model, forward_numpy, model_json, read_checkpoint

    torch.manual_seed(0)
    m = DnCNNU(depth=4, width=8, in_channels=2)
    with torch.no_grad():  # non-trivial batch-norm statistics
        for mod in m.modules():
            if isinstance(mod, torch.nn.BatchNorm2d):
                mod.running_mean.uniform_(-0.2, 0.2)
                mod.running_var.uniform_(0.5, 2.0)
                mod.weight.uniform_(0.5, 1.5)
                mod.bias.uniform_(-0.1, 0.1)
    m.eval()
    save_model(m, tmp_path / "m.pt")
    ck = read_checkpoint(tmp_path / "m.pt")
    assert ck["hparams"]["in_channels"] == 2
    folded = fold_model(ck)
    x = np.random.default_rng(0).random((24, 20, 2)).astype(np.float32)
    mean, logvar = forward_numpy(folded, x)
    with torch.no_grad():
        tm, tl = m(torch.from_numpy(x.transpose(2, 0, 1)[None].copy()))
    assert np.allclose(mean, tm[0, 0].numpy(), atol=1e-5)
    assert np.allclose(logvar, tl[0, 0].numpy(), atol=1e-4)
    js = model_json(folded)
    assert len(js["body"]) == 3 and js["body"][0]["shape"] == [3, 3, 2, 8]


def test_lomo_end_to_end(fake_fmd, tmp_path):
    import pandas as pd

    from udenoise.lomo import collect, run_lomo

    fmd.build_cache(fake_fmd, tmp_path / "cache")
    cfg = {
        "fmd": {"cache": str(tmp_path / "cache"), "n_ref": 4, "patch": 16, "seed": 0,
                "test_fovs": ["19"], "val_fovs": ["2"], "train_configs": [], "shift_configs": []},
        "fmd_model": {"depth": 3, "width": 8},
        "fmd_train": {"seed": 0, "device": "cpu", "count_range": [1, 4], "crop": 32, "batch": 2,
                      "iters": 2, "lr": 1e-3, "loss": "mse+nll", "val_every": 2,
                      "val_counts": [1], "num_workers": 0},
        "fmd_eval": {"device": "cpu", "models": {}},
        "fmd_acq": {"device": "cpu", "rounds": 2, "frac": 0.25, "uniform_counts": [1, 2, 4],
                    "n_boot": 10, "signals": [], "conditions": []},
        "lomo": {"seeds": [0, 1], "unseen_max_fovs": 2, "denoise_counts": [1, 2],
                 "signals": ["learned_variance", "expected_reduction", "random", "oracle"],
                 "folds": [{"name": "hold_confocal", "train": ["TwoPhoton_*", "WideField_*"],
                            "test": ["Confocal_*"]},
                           {"name": "hold_widefield", "train": ["Confocal_*", "TwoPhoton_*"],
                            "test": ["WideField_*"]}]},
    }
    agg = run_lomo(cfg, tmp_path / "runs", tmp_path / "out", seeds=[0])
    assert set(agg["fold"]) == {"hold_confocal", "hold_widefield"}
    assert set(agg["cond"]) == {"seen", "unseen"} and (agg["n_seeds"] == 1).all()
    runs = pd.read_csv(tmp_path / "out" / "runs.csv")
    assert len(runs) == 2 * 2 * 4  # folds x conditions x signals
    mtime = (tmp_path / "runs" / "hold_confocal_s0" / "final.pt").stat().st_mtime
    run_lomo(cfg, tmp_path / "runs", tmp_path / "out", seeds=[0])  # resumes: nothing retrained
    assert (tmp_path / "runs" / "hold_confocal_s0" / "final.pt").stat().st_mtime == mtime
    assert len(collect(cfg, tmp_path / "out")) == len(agg)


def test_forecast_end_to_end(fake_fmd, tmp_path):
    import numpy as np

    from udenoise.forecast import report
    from udenoise.forecast_run import run_forecast
    from udenoise.lomo import run_lomo

    fmd.build_cache(fake_fmd, tmp_path / "cache")
    cfg = {
        "fmd": {"cache": str(tmp_path / "cache"), "n_ref": 4, "patch": 16, "seed": 0,
                "test_fovs": ["19"], "val_fovs": ["2"], "train_configs": [], "shift_configs": []},
        "fmd_model": {"depth": 3, "width": 8},
        "fmd_train": {"seed": 0, "device": "cpu", "count_range": [1, 4], "crop": 32, "batch": 2,
                      "iters": 2, "lr": 1e-3, "loss": "mse+nll", "val_every": 2,
                      "val_counts": [1], "num_workers": 0},
        "fmd_eval": {"device": "cpu", "models": {}},
        "fmd_acq": {"device": "cpu", "rounds": 2, "frac": 0.25, "uniform_counts": [1, 2, 4],
                    "n_boot": 10, "signals": [], "conditions": []},
        "lomo": {"seeds": [0], "unseen_max_fovs": 2, "denoise_counts": [1],
                 "signals": ["expected_reduction", "oracle"],
                 "folds": [{"name": "hold_widefield", "train": ["Confocal_*", "TwoPhoton_*"],
                            "test": ["WideField_*"]}]},
        "forecast": {"device": "cpu", "dose": 4, "include_edge": False, "alpha_counts": [1, 2]},
    }
    run_lomo(cfg, tmp_path / "runs", tmp_path / "out")
    df = run_forecast(cfg, tmp_path / "fc", tmp_path / "runs", tmp_path / "out")
    assert set(df["cond"]) == {"seen", "unseen"} and len(df) == 2 + 2
    for c in ("psnr_oneshot", "psnr_probe_pred", "psnr_probe_meas", "psnr_even", "F_meas_probe"):
        assert np.isfinite(df[c]).all(), c
    mtime = (tmp_path / "fc" / "runs" / "hold_widefield_s0.csv").stat().st_mtime
    run_forecast(cfg, tmp_path / "fc", tmp_path / "runs", tmp_path / "out")  # resumes
    assert (tmp_path / "fc" / "runs" / "hold_widefield_s0.csv").stat().st_mtime == mtime
    t = report(df)
    assert len(t["realized"]) == len(df) and np.isfinite(t["realized"]["gain_oneshot"]).all()
