"""PyTorch parts. Skipped automatically where torch is not installed."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from udenoise.infer import predict, predict_ensemble, predict_tta  # noqa: E402
from udenoise.losses import KINDS, denoise_loss  # noqa: E402
from udenoise.models import DnCNNU, load_model, save_model  # noqa: E402
from udenoise.routing import conv_flops_per_pixel  # noqa: E402


def test_shapes_flops_and_checkpoint(tmp_path):
    m = DnCNNU(depth=5, width=16).eval()
    x = torch.rand(2, 1, 37, 41)
    mean, logvar = m(x)
    assert mean.shape == x.shape and logvar.shape == x.shape
    assert m.flops_per_pixel(with_var=False) == conv_flops_per_pixel(5, 16, out_ch=1)
    save_model(m, tmp_path / "m.pt")
    m2 = load_model(tmp_path / "m.pt")
    assert torch.allclose(m2(x)[0], mean, atol=1e-6)


def test_detached_variance_does_not_touch_the_denoiser():
    torch.manual_seed(0)
    m = DnCNNU(depth=4, width=8, detach_var=True).train()
    x, y = torch.rand(4, 1, 24, 24), torch.rand(4, 1, 24, 24)
    mean, logvar = m(x)
    _, st = denoise_loss(mean, logvar, y, "mse+nll")
    nll_only = 0.5 * (logvar + (mean.detach() - y) ** 2 * torch.exp(-logvar)).mean()
    nll_only.backward()
    assert all(p.grad is None or p.grad.abs().max() == 0 for p in m.body.parameters())
    assert any(p.grad is not None and p.grad.abs().max() > 0 for p in m.var_head.parameters())


@pytest.mark.parametrize("kind", KINDS)
def test_losses_are_finite(kind):
    m = DnCNNU(depth=4, width=8)
    x = torch.rand(2, 1, 16, 16)
    loss, st = denoise_loss(*m(x), x, kind)
    loss.backward()
    assert torch.isfinite(loss) and np.isfinite(st["nll"])


def test_inference_helpers(camera):
    dev = torch.device("cpu")
    ms = [DnCNNU(depth=4, width=8, logvar_init=-6.0).eval() for _ in range(3)]
    mean, var = predict(ms[0], camera, dev)
    assert mean.shape == camera.shape and (var > 0).all()
    t = predict_tta(ms[0], camera, dev)
    assert t["mean"].shape == camera.shape and (t["tta_var"] >= 0).all()
    e = predict_ensemble(ms, camera, dev)
    assert np.allclose(e["member0_mean"], mean, atol=1e-5) and (e["epistemic"] >= 0).all()


def test_short_training_run(smoke_root, tmp_path):
    from udenoise.config import load_config
    from udenoise.train import train

    cfg = load_config(
        "configs/base.yaml",
        "configs/light.yaml",
        overrides=[
            f"data.train_dir={smoke_root}/Train",
            "data.n_val=2",
            "train.iters=6",
            "train.val_every=3",
            "train.batch=8",
            "train.num_workers=0",
            "train.device=cpu",
        ],
    )
    s = train(cfg, tmp_path / "run")
    assert (tmp_path / "run" / "final.pt").exists() and s["params"] > 0


def test_gain_router_parts():
    from udenoise.router import GainRouter, pairwise_rank_loss, predict_gain

    for unc in (True, False):
        r = GainRouter(use_uncertainty=unc).eval()
        x = torch.rand(2, 1, 64, 64)
        assert r(x, x, torch.full_like(x, -7.0)).shape == (2, 1, 64, 64)
        assert r.flops_per_pixel() > 0
    t = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    assert pairwise_rank_loss(t, t) < pairwise_rank_loss(-t, t)
    g = predict_gain(
        GainRouter().eval(),
        np.zeros((40, 48), np.float32),
        np.zeros((40, 48), np.float32),
        np.full((40, 48), 1e-3, np.float32),
        torch.device("cpu"),
    )
    assert g.shape == (40, 48)


def test_short_router_run(smoke_root, tmp_path):
    from udenoise.config import load_config
    from udenoise.router import load_router, train_router

    for name, depth in (("light", 4), ("heavy", 6)):
        save_model(DnCNNU(depth=depth, width=8), tmp_path / f"{name}.pt")
    cfg = load_config(
        "configs/base.yaml",
        overrides=[
            f"data.train_dir={smoke_root}/Train",
            "data.n_val=2",
            f"eval.light_models=[{tmp_path}/light.pt]",
            f"eval.heavy_model={tmp_path}/heavy.pt",
            "router.iters=4",
            "router.val_every=2",
            "router.batch=2",
            "router.device=cpu",
        ],
    )
    s = train_router(cfg, tmp_path / "router")
    assert (tmp_path / "router" / "best.pt").exists() and s["flops_per_pixel"] > 0
    assert load_router(tmp_path / "router" / "best.pt").use_uncertainty
