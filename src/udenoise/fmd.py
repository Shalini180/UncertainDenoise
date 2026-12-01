"""Real fluorescence microscopy noise (FMD) and a simulated re-imaging microscope.

FMD (Zhang et al., "A Poisson-Gaussian Denoising Dataset with Real Fluorescence Microscopy
Images", CVPR 2019): 12 configurations (microscope type x sample), 20 fields of view (FOVs) per
configuration, 50 raw noisy frames per FOV of a fixed, static sample. Imaging a region for longer
is the same as averaging more of its frames, so the raw frames let us simulate a microscope that
re-images only some regions, with real noise and no hardware.

Two choices made here, and why:

* Independent reference. The dataset's own ground truth averages all 50 frames. If the frames we
  "acquire" were also inside that average, the reference would share their noise and every extra
  frame would look better than it is. Each FOV's frames are therefore split once (fixed seed):
  `n_pool` frames can be acquired, the other `n_ref` frames are averaged into the reference and
  never acquired.
* Patches. Re-imaging decisions are made per square patch (default 32 x 32 pixels), like the
  routing decisions in the rest of this project.

The on-disk layout is discovered, not assumed: any folder named `raw` whose sub-folders hold
frames is taken as `<configuration>/raw/<fov>/<frames>`.
"""

from __future__ import annotations

import fnmatch
import json
import zlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from PIL import Image

from .data import EXTS

MIN_FRAMES = 8  # a FOV folder needs at least this many frames to be used


# ---------------------------------------------------------------- discovery and caching


def discover(root: str | Path) -> dict[str, dict[str, list[Path]]]:
    """{configuration: {fov: [frame paths, sorted]}} for every `raw/<fov>/` folder under root."""
    out: dict[str, dict[str, list[Path]]] = {}
    for raw in sorted(Path(root).rglob("raw")):
        if not raw.is_dir():
            continue
        for fov in sorted(p for p in raw.iterdir() if p.is_dir()):
            frames = sorted(f for f in fov.iterdir() if f.suffix.lower() in EXTS)
            if len(frames) >= MIN_FRAMES:
                out.setdefault(raw.parent.name, {})[fov.name] = frames
    return out


def read_frame(path: Path) -> np.ndarray:
    """A frame as stored: uint8 or uint16 grayscale (colour files are converted to gray)."""
    with Image.open(path) as im:
        if im.mode in ("I;16", "I;16B", "I;16L"):
            return np.asarray(im, dtype=np.uint16)
        if im.mode == "I":
            return np.asarray(im).clip(0, 65535).astype(np.uint16)
        return np.asarray(im.convert("L"), dtype=np.uint8)


def cache_fov(frames: list[Path], out_path: Path) -> np.ndarray:
    """Stack a FOV's frames into one .npy in their native integer type (memory-mapped later)."""
    stack = np.stack([read_frame(f) for f in frames])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_path, stack)
    return stack


def build_cache(root: str | Path, cache: str | Path) -> dict:
    """Cache every discovered FOV and write index.json; returns the index."""
    cache = Path(cache)
    index: dict = {"source": str(root), "configs": {}}
    for config, fovs in discover(root).items():
        entry = {}
        for fov, frames in fovs.items():
            path = cache / config / f"{fov}.npy"
            stack = np.load(path, mmap_mode="r") if path.exists() else cache_fov(frames, path)
            f, h, w = stack.shape
            entry[fov] = {
                "path": str(path.relative_to(cache)),
                "frames": int(f),
                "height": int(h),
                "width": int(w),
                "scale": 65535 if stack.dtype == np.uint16 else 255,
            }
        index["configs"][config] = entry
    cache.mkdir(parents=True, exist_ok=True)
    (cache / "index.json").write_text(json.dumps(index, indent=1))
    return index


def load_index(cache: str | Path) -> dict:
    p = Path(cache) / "index.json"
    if not p.exists():
        raise FileNotFoundError(f"{p} missing: run scripts/get_fmd.sh")
    return json.loads(p.read_text())


def select(
    index: dict,
    configs: list[str],
    fovs: list[str] | None = None,
    exclude_fovs: list[str] | None = None,
) -> list[tuple[str, str]]:
    """(configuration, fov) pairs; configuration names may use shell wildcards (Confocal_*)."""
    out = []
    for config in sorted(index["configs"]):
        if not any(fnmatch.fnmatch(config, pat) for pat in configs):
            continue
        for fov in sorted(index["configs"][config], key=_fov_key):
            if fovs is not None and fov not in fovs:
                continue
            if exclude_fovs and fov in exclude_fovs:
                continue
            out.append((config, fov))
    return out


def _fov_key(name: str):
    """Numeric FOV names sort as numbers (2 before 10)."""
    return (0, int(name)) if name.isdigit() else (1, name)


def load_stack(cache: str | Path, index: dict, config: str, fov: str) -> tuple[np.ndarray, int]:
    """(frames, H, W) in the stored integer type, memory-mapped, and the value of full scale."""
    e = index["configs"][config][fov]
    return np.load(Path(cache) / e["path"], mmap_mode="r"), int(e.get("scale", 255))


# ---------------------------------------------------------------- frame split and simulator


def split_frames(n_frames: int, n_ref: int, key: str, seed: int = 0):
    """Fixed split of a FOV's frame indices into (acquisition pool, reference)."""
    if not 0 < n_ref < n_frames:
        raise ValueError(f"n_ref={n_ref} must be between 1 and {n_frames - 1}")
    order = np.random.default_rng([seed, zlib.crc32(key.encode())]).permutation(n_frames)
    return np.sort(order[n_ref:]), np.sort(order[:n_ref])


def crop_to_grid(a: np.ndarray, patch: int) -> np.ndarray:
    h, w = a.shape[-2:]
    return a[..., : h - h % patch, : w - w % patch]


def patch_to_pixels(grid: np.ndarray, patch: int) -> np.ndarray:
    return np.repeat(np.repeat(grid, patch, axis=0), patch, axis=1)


@dataclass
class Acquisition:
    """A microscope that has acquired `counts[i, j]` frames of patch (i, j).

    `pool` holds the frames that may be acquired, in acquisition order. Re-imaging a patch adds
    its next frames; the image is the per-pixel mean of the frames acquired so far. Light dose is
    measured in full-frame exposures: counts.mean().
    """

    pool: np.ndarray  # (F, H, W), H and W multiples of patch
    patch: int = 32
    start: int = 1
    counts: np.ndarray = field(init=False)
    _sum: np.ndarray = field(init=False)

    def __post_init__(self):
        f, h, w = self.pool.shape
        if h % self.patch or w % self.patch:
            raise ValueError("crop the pool to a multiple of the patch size first (crop_to_grid)")
        if not 1 <= self.start <= f:
            raise ValueError(f"start={self.start} must be between 1 and {f}")
        self.counts = np.full((h // self.patch, w // self.patch), self.start, dtype=np.int32)
        self._sum = np.asarray(self.pool[: self.start], dtype=np.float32).sum(0)

    @property
    def max_frames(self) -> int:
        return self.pool.shape[0]

    def image(self) -> np.ndarray:
        return self._sum / self.count_map()

    def count_map(self) -> np.ndarray:
        return patch_to_pixels(self.counts, self.patch).astype(np.float32)

    def dose(self) -> float:
        return float(self.counts.mean())

    def acquire(self, mask: np.ndarray, k: int = 1) -> int:
        """Add up to k frames to every masked patch (capped at the pool size); returns how many
        patch-frames were actually acquired."""
        p, added = self.patch, 0
        for i, j in zip(*np.nonzero(mask), strict=True):
            n = int(self.counts[i, j])
            m = min(k, self.max_frames - n)
            if m <= 0:
                continue
            ys, xs = slice(i * p, (i + 1) * p), slice(j * p, (j + 1) * p)
            self._sum[ys, xs] += np.asarray(self.pool[n : n + m, ys, xs], dtype=np.float32).sum(0)
            self.counts[i, j] = n + m
            added += m
        return added

    def preview(self, mask: np.ndarray, k: int = 1) -> np.ndarray:
        """The image as it would look after acquire(mask, k), without changing the state."""
        trial = Acquisition.__new__(Acquisition)
        trial.pool, trial.patch, trial.start = self.pool, self.patch, self.start
        trial.counts, trial._sum = self.counts.copy(), self._sum.copy()
        trial.acquire(mask, k)
        return trial.image()


class FramePool:
    """A FOV's acquisition frames, read on demand from the memory-mapped .npy and scaled to
    [0, 1]. Indexing works like a (frames, H, W) float32 array: pool[3], pool[:2],
    pool[[0, 4], 10:42, 0:32]. Nothing is held in memory, and pickling (for DataLoader workers)
    sends only the file path; each process reopens the file itself."""

    def __init__(self, path, idx, scale: float, hw: tuple[int, int]):
        self.path, self.idx = str(path), np.asarray(idx)
        self.scale, self.hw = float(scale), (int(hw[0]), int(hw[1]))
        self._stack = None

    def _arr(self) -> np.ndarray:
        if self._stack is None:
            self._stack = np.load(self.path, mmap_mode="r")[:, : self.hw[0], : self.hw[1]]
        return self._stack

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_stack"] = None
        return state

    @property
    def shape(self) -> tuple[int, int, int]:
        return (len(self.idx), *self.hw)

    def __len__(self) -> int:
        return len(self.idx)

    def __getitem__(self, key) -> np.ndarray:
        key = key if isinstance(key, tuple) else (key,)
        out = self._arr()[(self.idx[key[0]], *key[1:])]
        return np.asarray(out, dtype=np.float32) / self.scale


@dataclass
class FOV:
    """One field of view, split into an acquisition pool and an independent reference.

    `reference_var` is the per-pixel variance of the reference itself (sample variance of the
    reference frames / their number). The reference frames are disjoint from anything acquired,
    so its noise is independent of any estimate and E[(est - ref)^2] = E[(est - truth)^2] +
    E[reference_var]: subtracting it gives an unbiased error against the unknown truth
    (`corrected_mse`)."""

    config: str
    fov: str
    pool: FramePool
    reference: np.ndarray  # (H, W) float32, mean of the reference frames
    reference_var: np.ndarray  # (H, W) float32

    @classmethod
    def load(cls, cache, index, config, fov, n_ref: int = 25, patch: int = 32, seed: int = 0):
        stack, scale = load_stack(cache, index, config, fov)
        stack = crop_to_grid(stack, patch)
        pool_idx, ref_idx = split_frames(stack.shape[0], n_ref, f"{config}/{fov}", seed)
        ref_frames = np.asarray(stack[ref_idx], dtype=np.float32) / scale
        ref = ref_frames.mean(0)
        ref_var = ref_frames.var(0, ddof=1) / len(ref_idx)
        path = Path(cache) / index["configs"][config][fov]["path"]
        pool = FramePool(path, pool_idx, scale, stack.shape[1:])
        return cls(config, fov, pool, ref, ref_var)

    def corrected_mse(self, est: np.ndarray) -> float:
        """Unbiased MSE of est against the noise-free (unknown) image; see class docstring."""
        return float(np.mean((est - self.reference) ** 2) - np.mean(self.reference_var))

    def acquisition(self, patch: int = 32, start: int = 1) -> Acquisition:
        return Acquisition(self.pool, patch, start)


# ---------------------------------------------------------------- training crops


def psnr_from_mse(mse: float) -> float:
    return float(10 * np.log10(1.0 / max(mse, 1e-12)))


def count_input(counts_px: np.ndarray) -> np.ndarray:
    """What the denoiser is told about each pixel: 1/sqrt(frames), the relative noise level."""
    return (1.0 / np.sqrt(counts_px)).astype(np.float32)


def training_crop(
    fov: FOV,
    size: int,
    patch: int,
    count_range: tuple[int, int],
    rng: np.random.Generator,
    p_uniform: float = 0.5,
):
    """(input mean image, count map, reference) for a random crop. Frame counts are either the same
    everywhere (p_uniform) or drawn per patch, so the denoiser sees partially re-imaged images.
    Counts are log-uniform in count_range (inclusive) and use random frames from the pool."""
    lo, hi = count_range
    hi = min(hi, fov.pool.shape[0])
    f, h, w = fov.pool.shape
    y = int(rng.integers(0, (h - size) // patch + 1)) * patch
    x = int(rng.integers(0, (w - size) // patch + 1)) * patch
    g = size // patch

    def draw(shape):  # log-uniform integers in [lo, hi]
        return np.floor(np.exp(rng.uniform(np.log(lo), np.log(hi + 1), shape))).clip(lo, hi)

    uniform = rng.random() < p_uniform
    counts = (np.full((g, g), draw(())) if uniform else draw((g, g))).astype(int)
    img = np.empty((size, size), np.float32)
    for i in range(g):
        for j in range(g):
            idx = rng.choice(f, size=counts[i, j], replace=False)
            ys = slice(y + i * patch, y + (i + 1) * patch)
            xs = slice(x + j * patch, x + (j + 1) * patch)
            out = (slice(i * patch, (i + 1) * patch), slice(j * patch, (j + 1) * patch))
            img[out] = fov.pool[idx, ys, xs].mean(0)
    ref = fov.reference[y : y + size, x : x + size]
    return img, patch_to_pixels(counts, patch).astype(np.float32), ref


def nested_crop(
    fov: FOV,
    size: int,
    patch: int,
    count_range: tuple[int, int],
    rng: np.random.Generator,
    p_uniform: float = 0.5,
):
    """Like training_crop, but also returns the same crop after one more frame in every patch
    (nested: the extra frame is added to the frames already used). For learning the gain of
    re-imaging. Returns (img_n, counts_n, img_next, counts_next, reference); patches already at
    the pool size do not change."""
    lo, hi = count_range
    f, h, w = fov.pool.shape
    hi = min(hi, f)
    y = int(rng.integers(0, (h - size) // patch + 1)) * patch
    x = int(rng.integers(0, (w - size) // patch + 1)) * patch
    g = size // patch

    def draw(shape):
        return np.floor(np.exp(rng.uniform(np.log(lo), np.log(hi + 1), shape))).clip(lo, hi)

    uniform = rng.random() < p_uniform
    counts = (np.full((g, g), draw(())) if uniform else draw((g, g))).astype(int)
    counts_next = np.minimum(counts + 1, f)
    img = np.empty((size, size), np.float32)
    img_next = np.empty((size, size), np.float32)
    for i in range(g):
        for j in range(g):
            order = rng.permutation(f)[: counts_next[i, j]]
            ys = slice(y + i * patch, y + (i + 1) * patch)
            xs = slice(x + j * patch, x + (j + 1) * patch)
            frames = fov.pool[order, ys, xs]
            out = (slice(i * patch, (i + 1) * patch), slice(j * patch, (j + 1) * patch))
            img[out] = frames[: counts[i, j]].mean(0)
            img_next[out] = frames.mean(0)
    ref = fov.reference[y : y + size, x : x + size]
    px = (patch_to_pixels(counts, patch), patch_to_pixels(counts_next, patch))
    return img, px[0].astype(np.float32), img_next, px[1].astype(np.float32), ref


def top_k_mask(scores: np.ndarray, eligible: np.ndarray, k: int) -> np.ndarray:
    """Boolean mask of the k highest-scoring eligible patches (ties broken by position)."""
    s = np.where(eligible, scores, -np.inf).ravel()
    k = min(k, int(eligible.sum()))
    mask = np.zeros(s.size, bool)
    if k > 0:
        mask[np.argsort(-s, kind="stable")[:k]] = True
    return mask.reshape(scores.shape)


def selectivity(chosen: float, random_expected: float, oracle: float) -> float:
    """0 = no better than random, 1 = as good as the oracle (nan if the oracle has no edge)."""
    d = oracle - random_expected
    return float((chosen - random_expected) / d) if abs(d) > 1e-15 else float("nan")
