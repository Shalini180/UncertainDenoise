"""FMD discovery, caching, frame split and the re-imaging simulator, on a fake FMD tree."""

import numpy as np
import pytest
from PIL import Image

from udenoise import fmd


def _write(folder, frames, bits=8):
    folder.mkdir(parents=True)
    for t, f in enumerate(frames):
        a = np.clip(f, 0, 1)
        full, dtype = (255, np.uint8) if bits == 8 else (65535, np.uint16)
        a = (a * full).round().astype(dtype)
        Image.fromarray(a).save(folder / f"frame_{t:02d}.png")


@pytest.fixture
def fake_fmd(tmp_path):
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[:64, :64]
    clean = (0.2 + 0.6 * (np.sin(xx / 6) * np.cos(yy / 9) > 0)).astype(np.float32)
    root = tmp_path / "dataset"
    for config, bits in (("Confocal_FISH", 8), ("TwoPhoton_MICE", 8), ("WideField_BPAE_B", 16)):
        for fov in ("1", "2", "19"):
            frames = [rng.poisson(clean * 40) / 40 for _ in range(12)]
            _write(root / config / "raw" / fov, frames, bits)
        _write(root / config / "gt" / "1", [clean])  # decoy: not a raw folder
    _write(root / "Confocal_FISH" / "raw" / "short", [clean] * 3)  # too few frames: ignored
    return root


def test_discover(fake_fmd):
    found = fmd.discover(fake_fmd)
    assert set(found) == {"Confocal_FISH", "TwoPhoton_MICE", "WideField_BPAE_B"}
    assert set(found["Confocal_FISH"]) == {"1", "2", "19"}
    assert all(len(v) == 12 for fovs in found.values() for v in fovs.values())


def test_cache_select_and_load(fake_fmd, tmp_path):
    index = fmd.build_cache(fake_fmd, tmp_path / "cache")
    assert index["configs"]["WideField_BPAE_B"]["1"]["scale"] == 65535
    assert index["configs"]["Confocal_FISH"]["1"]["scale"] == 255
    assert fmd.load_index(tmp_path / "cache") == index
    sel = fmd.select(index, ["Confocal_*", "TwoPhoton_*"], exclude_fovs=["19"])
    assert sel == [("Confocal_FISH", "1"), ("Confocal_FISH", "2"),
                   ("TwoPhoton_MICE", "1"), ("TwoPhoton_MICE", "2")]
    assert fmd.select(index, ["WideField_*"], fovs=["19"]) == [("WideField_BPAE_B", "19")]
    for config in ("Confocal_FISH", "WideField_BPAE_B"):
        f = fmd.FOV.load(tmp_path / "cache", index, config, "1", n_ref=4, patch=16)
        assert f.pool.shape == (8, 64, 64) and f.reference.shape == (64, 64)
        assert 0.1 < f.reference.mean() < 0.7  # both bit depths end up on the same [0, 1] scale


def test_split_frames_is_disjoint_and_fixed():
    pool, ref = fmd.split_frames(50, 25, "Confocal_FISH/1")
    assert len(pool) == 25 and len(ref) == 25
    assert set(pool) | set(ref) == set(range(50)) and not set(pool) & set(ref)
    assert np.array_equal(ref, fmd.split_frames(50, 25, "Confocal_FISH/1")[1])
    assert not np.array_equal(ref, fmd.split_frames(50, 25, "Confocal_FISH/2")[1])
    with pytest.raises(ValueError):
        fmd.split_frames(10, 10, "x")


def test_acquisition_matches_frame_means():
    rng = np.random.default_rng(1)
    pool = rng.random((6, 64, 64)).astype(np.float32)
    acq = fmd.Acquisition(pool, patch=32, start=1)
    assert np.allclose(acq.image(), pool[0]) and acq.dose() == 1.0
    mask = np.array([[True, False], [False, False]])
    before = acq.image().copy()
    preview = acq.preview(mask, k=2)
    assert np.array_equal(acq.image(), before) and acq.dose() == 1.0  # preview changes nothing
    assert acq.acquire(mask, k=2) == 2
    assert np.allclose(acq.image(), preview)
    assert np.allclose(acq.image()[:32, :32], pool[:3, :32, :32].mean(0))
    assert np.allclose(acq.image()[32:, 32:], pool[0, 32:, 32:])
    assert acq.dose() == pytest.approx((3 + 1 + 1 + 1) / 4)
    assert acq.acquire(mask, k=10) == 3 and acq.counts[0, 0] == 6  # capped at the pool size
    assert np.array_equal(acq.count_map()[:32, :32], np.full((32, 32), 6.0))


def test_reference_never_uses_pool_frames(tmp_path):
    # frame t has constant value t/255, so each average reveals exactly which frames it used
    root = tmp_path / "ds"
    _write(root / "Confocal_X" / "raw" / "1", [np.full((32, 32), t / 255) for t in range(20)])
    index = fmd.build_cache(root, tmp_path / "cache")
    f = fmd.FOV.load(tmp_path / "cache", index, "Confocal_X", "1", n_ref=8, patch=16)
    pool_idx, ref_idx = fmd.split_frames(20, 8, "Confocal_X/1")
    assert np.allclose(f.reference, ref_idx.mean() / 255, atol=1e-6)
    assert np.allclose(f.pool[:, 0, 0] * 255, pool_idx, atol=1e-4)


def test_training_crop(fake_fmd, tmp_path):
    index = fmd.build_cache(fake_fmd, tmp_path / "cache")
    f = fmd.FOV.load(tmp_path / "cache", index, "Confocal_FISH", "1", n_ref=4, patch=16)
    rng = np.random.default_rng(0)
    seen = set()
    for _ in range(40):
        img, counts, ref = fmd.training_crop(f, 32, 16, (1, 8), rng)
        assert img.shape == counts.shape == ref.shape == (32, 32)
        assert counts.min() >= 1 and counts.max() <= 8
        seen |= set(np.unique(counts).astype(int))
    assert {1, 8} <= seen  # both ends of the range occur
    assert np.allclose(fmd.count_input(np.array([1.0, 4.0])), [1.0, 0.5])


def test_frame_pool_pickles_without_data(fake_fmd, tmp_path):
    import pickle

    index = fmd.build_cache(fake_fmd, tmp_path / "cache")
    f = fmd.FOV.load(tmp_path / "cache", index, "Confocal_FISH", "1", n_ref=4, patch=16)
    first = f.pool[0].copy()  # opens the memory map
    blob = pickle.dumps(f.pool)
    assert len(blob) < 5_000  # path and indices only, not the frames
    assert np.array_equal(pickle.loads(blob)[0], first)


def test_corrected_mse_removes_reference_noise():
    rng = np.random.default_rng(0)
    truth = rng.random((64, 64)).astype(np.float32)
    frames = truth + 0.1 * rng.standard_normal((40, 64, 64)).astype(np.float32)
    ref_frames = frames[20:]
    f = fmd.FOV("c", "1", None, ref_frames.mean(0), ref_frames.var(0, ddof=1) / 20)
    est = frames[:4].mean(0)  # independent of the reference; true MSE = 0.01 / 4
    assert f.corrected_mse(est) == pytest.approx(0.0025, rel=0.05)
    assert np.mean((est - f.reference) ** 2) > 0.0029  # uncorrected is biased upwards


def test_nested_crop_adds_exactly_one_frame(fake_fmd, tmp_path):
    index = fmd.build_cache(fake_fmd, tmp_path / "cache")
    f = fmd.FOV.load(tmp_path / "cache", index, "Confocal_FISH", "1", n_ref=4, patch=16)
    rng = np.random.default_rng(3)
    for _ in range(10):
        img, c, nxt, c2, ref = fmd.nested_crop(f, 32, 16, (1, 8), rng)
        assert img.shape == nxt.shape == ref.shape == (32, 32)
        assert np.array_equal(c2, np.minimum(c + 1, 8))
        grew = c2 > c
        # nested: next = (n * img + new frame) / (n + 1), so the new frame lies in [0, 1]
        new = (nxt * c2 - img * c)[grew]
        assert new.min() >= -1e-4 and new.max() <= 1 + 1e-4
        assert np.allclose(nxt[~grew], img[~grew])


def test_top_k_and_selectivity():
    s = np.array([[0.1, 0.9], [0.5, 0.7]])
    elig = np.array([[True, False], [True, True]])
    assert np.array_equal(fmd.top_k_mask(s, elig, 2), [[False, False], [True, True]])
    assert fmd.top_k_mask(s, elig, 9).sum() == 3
    assert fmd.selectivity(0.5, 0.5, 1.0) == 0.0 and fmd.selectivity(1.0, 0.5, 1.0) == 1.0
    assert np.isnan(fmd.selectivity(1.0, 0.5, 0.5))


def test_app_crop_and_conv():
    from udenoise.app_export import best_crop, conv3x3

    ref = np.zeros((128, 128), np.float32)
    ref[80:96, 40:56] = 1.0  # one bright cell: the chosen window must contain all of it
    y, x = best_crop(ref, 64, 32)
    assert y % 32 == 0 and x % 32 == 0 and y <= 80 and y + 64 >= 96 and x <= 40 and x + 64 >= 56
    rng = np.random.default_rng(1)
    x = rng.random((6, 5, 2)).astype(np.float32)
    layer = {"w": rng.standard_normal((3, 3, 2, 3)).astype(np.float32), "b": np.ones(3, np.float32)}
    p = np.pad(x, ((1, 1), (1, 1), (0, 0)))
    naive = np.ones((6, 5, 3), np.float32)
    for y in range(6):
        for xx in range(5):
            naive[y, xx] += np.einsum("hwi,hwio->o", p[y : y + 3, xx : xx + 3], layer["w"])
    assert np.allclose(conv3x3(x, layer), naive, atol=1e-5)
