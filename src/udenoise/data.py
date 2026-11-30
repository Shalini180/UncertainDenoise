"""Images, patches and noise (numpy only; the torch wrapper lives in torch_data.py).

Conventions: grayscale float32 images in [0, 1], shape (H, W). Noise levels are given on the
0-255 scale (sigma=25 means std 25/255), as in the denoising literature.
"""

from __future__ import annotations

import zlib
from pathlib import Path

import numpy as np
from PIL import Image

EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def list_images(folder: str | Path) -> list[Path]:
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"{folder} not found (see scripts/get_data.sh)")
    files = sorted(p for p in folder.iterdir() if p.suffix.lower() in EXTS)
    if not files:
        raise FileNotFoundError(f"no images in {folder}")
    return files


def load_gray(path: str | Path) -> np.ndarray:
    """Load as grayscale float32 in [0, 1]. 16-bit PNGs keep their precision."""
    with Image.open(path) as im:
        if im.mode in ("I;16", "I;16B", "I"):
            a = np.asarray(im, dtype=np.float32) / 65535.0
        else:
            a = np.asarray(im.convert("L"), dtype=np.float32) / 255.0
    return np.ascontiguousarray(a)


def save_gray16(img: np.ndarray, path: str | Path) -> None:
    """Save a [0, 1] image as a 16-bit PNG (used for clean references, avoids 8-bit rounding)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    a = np.clip(np.round(img * 65535.0), 0, 65535).astype(np.uint16)
    Image.fromarray(a).save(path)


def train_val_split(files: list[Path], n_val: int, seed: int) -> tuple[list[Path], list[Path]]:
    """Image-level split: no patch of a validation image is ever seen in training."""
    idx = np.random.default_rng(seed).permutation(len(files))
    val = sorted(files[i] for i in idx[:n_val])
    train = sorted(files[i] for i in idx[n_val:])
    return train, val


def dihedral(a: np.ndarray, k: int) -> np.ndarray:
    """One of the 8 flips/rotations (k in 0..7), for augmentation and test-time augmentation."""
    out = np.rot90(a, k % 4, axes=(-2, -1))
    if k >= 4:
        out = np.flip(out, axis=-1)
    return out


def dihedral_inverse(a: np.ndarray, k: int) -> np.ndarray:
    out = np.flip(a, axis=-1) if k >= 4 else a
    return np.rot90(out, -(k % 4), axes=(-2, -1))


def random_patch(img: np.ndarray, size: int, rng: np.random.Generator) -> np.ndarray:
    h, w = img.shape
    y = int(rng.integers(0, h - size + 1))
    x = int(rng.integers(0, w - size + 1))
    return img[y : y + size, x : x + size]


def add_gaussian(clean: np.ndarray, sigma255: float, rng: np.random.Generator) -> np.ndarray:
    """Additive white Gaussian noise. Not clipped, following the DnCNN evaluation protocol."""
    return (
        clean + rng.standard_normal(clean.shape).astype(np.float32) * (sigma255 / 255.0)
    ).astype(np.float32)


def eval_rng(name: str, sigma255: float, seed: int = 0) -> np.random.Generator:
    """Deterministic noise per (image, sigma): every method sees the identical noisy input."""
    return np.random.default_rng([seed, zlib.crc32(f"{name}|{sigma255}".encode())])


def noisy_test_pairs(files: list[Path], sigma255: float, seed: int = 0):
    """Yield (name, clean, noisy) with reproducible synthetic noise."""
    for p in files:
        clean = load_gray(p)
        yield p.stem, clean, add_gaussian(clean, sigma255, eval_rng(p.stem, sigma255, seed))


def real_test_pairs(folder: str | Path):
    """Real-noise pairs stored as <name>_noisy.png / <name>_clean.png (phone or SIDD)."""
    folder = Path(folder)
    for noisy_path in sorted(folder.glob("*_noisy.png")):
        name = noisy_path.name[: -len("_noisy.png")]
        clean_path = folder / f"{name}_clean.png"
        if clean_path.exists():
            yield name, load_gray(clean_path), load_gray(noisy_path)
