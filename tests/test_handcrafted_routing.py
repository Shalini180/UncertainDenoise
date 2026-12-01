import numpy as np
import pytest

from udenoise import classical, handcrafted, metrics, routing
from udenoise.data import add_gaussian, eval_rng
from udenoise.realnoise import build_pair


@pytest.mark.parametrize("sigma", [15, 25, 50])
def test_noise_estimate(camera, sigma):
    noisy = add_gaussian(camera, sigma, eval_rng("cam", sigma))
    assert abs(classical.noise_sigma(noisy) * 255 - sigma) < 0.12 * sigma + 1


def test_components_and_combiner(camera):
    noisy = add_gaussian(camera, 25, eval_rng("cam", 25))
    cls = classical.all_classical(noisy)
    assert metrics.psnr(camera, cls["nlm"]) > metrics.psnr(camera, noisy) + 5
    comps = handcrafted.components(noisy, cls)
    assert set(comps) == set(handcrafted.COMPONENTS)
    for v in comps.values():
        assert v.shape == noisy.shape and np.isfinite(v).all()
    err = cls["nlm"] - camera
    feats = handcrafted.feature_stack(comps)
    comb = handcrafted.Combiner(max_iter=50).fit([feats], [np.abs(err)])
    m = comb.predict_map(feats, noisy.shape)
    assert m.shape == noisy.shape and (m >= 0).all()
    assert metrics.spearman(m, np.abs(err)) > 0.2


def test_u5_chromatic_runs():
    rgb = np.random.default_rng(0).random((32, 32, 3)).astype(np.float32)
    assert handcrafted.u5_chromatic(rgb).shape == (32, 32)


def test_routing_endpoints_and_oracle(camera):
    rng = np.random.default_rng(0)
    light = camera + rng.standard_normal(camera.shape).astype(np.float32) * 0.05
    heavy = camera + rng.standard_normal(camera.shape).astype(np.float32) * 0.02
    fr = np.array([0.0, 0.5, 1.0])
    oracle = routing.route_curve(camera, light, heavy, None, 32, fr, mode="oracle")
    rand = routing.route_curve(camera, light, heavy, None, 32, fr, mode="random")
    assert oracle[0] == pytest.approx(metrics.psnr(camera, light))
    assert oracle[-1] == pytest.approx(metrics.psnr(camera, heavy))
    assert oracle[1] >= rand[1]
    assert routing.conv_flops_per_pixel(17, 64) == 2 * (9 * 64 + 15 * 64 * 64 * 9 + 64 * 2 * 9)


def test_burst_averaging_recovers_clean(camera):
    rng = np.random.default_rng(0)
    from scipy import ndimage as ndi

    frames = []
    for i in range(12):
        shifted = ndi.shift(camera, (0.3 * (i % 3), -0.2 * (i % 2)), order=1, mode="reflect")
        frames.append(shifted + rng.standard_normal(camera.shape).astype(np.float32) * 0.05)
    pair = build_pair(frames)
    assert pair["n_frames"] == 11
    assert 10 < pair["noise_std_255"] < 17  # ~12.75 * sqrt(1 + 1/11)
    inner = (slice(16, -16), slice(16, -16))
    assert (
        metrics.psnr(camera[inner], pair["clean"][inner])
        > metrics.psnr(camera[inner], frames[0][inner]) + 6
    )


def test_combiner_std_is_calibrated_for_gaussian_errors():
    """A feature that encodes the true error std must give a calibrated std map (ENCE small)."""
    rng = np.random.default_rng(0)
    sigma = np.repeat(np.linspace(0.01, 0.2, 64)[:, None], 64, axis=1).astype(np.float32)
    feats = np.stack([sigma.ravel()] * 5, axis=1)
    errs = [np.abs(rng.standard_normal(sigma.shape) * sigma) for _ in range(20)]
    comb = handcrafted.Combiner(max_iter=100).fit([feats] * 20, errs, n_per_image=4096)
    std = comb.predict_std_map(feats, sigma.shape)
    assert np.median(std / sigma) == pytest.approx(1.0, abs=0.1)
    e = rng.standard_normal(sigma.shape) * sigma
    assert metrics.calibration_bins(std, e)["ence"] < 0.15


def test_polyu_pairing(tmp_path):
    from PIL import Image

    from udenoise.data import real_test_pairs
    from udenoise.realnoise import polyu_dataset

    d = tmp_path / "PolyU" / "CroppedImages"
    d.mkdir(parents=True)
    for name in ("Canon5D2_bag_Real", "Nikon800_door_real"):
        Image.new("RGB", (32, 32), (90, 90, 90)).save(d / f"{name}.JPG")
        ref = name[: name.lower().rfind("real")] + "mean"
        Image.new("RGB", (32, 32), (100, 100, 100)).save(d / f"{ref}.JPG")
    Image.new("RGB", (32, 32)).save(d / "orphan_Real.JPG")
    assert polyu_dataset(tmp_path / "PolyU", tmp_path / "out") == 2
    pairs = list(real_test_pairs(tmp_path / "out"))
    assert sorted(p[0] for p in pairs) == ["Canon5D2_bag", "Nikon800_door"]
    assert pairs[0][1].mean() > pairs[0][2].mean()
