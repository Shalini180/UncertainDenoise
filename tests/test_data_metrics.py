import numpy as np
import pytest

from udenoise import metrics
from udenoise.data import (
    add_gaussian,
    dihedral,
    dihedral_inverse,
    eval_rng,
    load_gray,
    real_test_pairs,
    save_gray16,
    train_val_split,
)


def test_dihedral_roundtrip():
    a = np.arange(12, dtype=np.float32).reshape(3, 4)
    outs = {dihedral(a, k).tobytes() + bytes(dihedral(a, k).shape) for k in range(8)}
    assert len(outs) == 8
    for k in range(8):
        assert np.array_equal(dihedral_inverse(dihedral(a, k), k), a)


def test_split_and_noise_are_deterministic(tmp_path):
    files = [tmp_path / f"{i}.png" for i in range(20)]
    tr, va = train_val_split(files, 5, seed=0)
    assert len(va) == 5 and not set(tr) & set(va)
    assert train_val_split(files, 5, seed=0) == (tr, va)
    c = np.zeros((64, 64), np.float32)
    n1 = add_gaussian(c, 25, eval_rng("x", 25))
    assert np.array_equal(n1, add_gaussian(c, 25, eval_rng("x", 25)))
    assert abs(n1.std() * 255 - 25) < 1.5


def test_16bit_roundtrip_and_real_pairs(tmp_path):
    a = np.random.default_rng(0).random((40, 50)).astype(np.float32)
    save_gray16(a, tmp_path / "s_clean.png")
    save_gray16(a * 0.9, tmp_path / "s_noisy.png")
    assert np.abs(load_gray(tmp_path / "s_clean.png") - a).max() < 1e-4
    pairs = list(real_test_pairs(tmp_path))
    assert len(pairs) == 1 and pairs[0][0] == "s"


def test_psnr_and_sparsification():
    rng = np.random.default_rng(0)
    clean = rng.random((64, 64))
    assert metrics.psnr(clean, clean + 0.1) == pytest.approx(20.0, abs=1e-6)
    err = rng.standard_normal((64, 64)) * np.linspace(0.1, 1, 64)
    oracle = metrics.sparsification(np.abs(err), err)
    assert oracle["ause"] == pytest.approx(0.0, abs=1e-9)
    good = metrics.sparsification(np.abs(err) + 0.3 * rng.random(err.shape), err)["ause"]
    const = metrics.sparsification(np.ones_like(err), err)["ause"]
    assert 0 < good < const
    assert metrics.spearman(np.ones_like(err), np.abs(err)) == 0.0


def test_calibration_of_a_perfect_gaussian_predictor():
    rng = np.random.default_rng(1)
    std = rng.uniform(0.01, 0.2, 200_000)
    err = rng.standard_normal(std.size) * std
    cb = metrics.calibration_bins(std, err)
    assert cb["ence"] < 0.03
    assert metrics.gaussian_nll(err, std**2) < metrics.gaussian_nll(err, (2 * std) ** 2)
