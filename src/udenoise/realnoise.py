"""Real-noise pairs: from your own phone bursts, and from SIDD.

Phone protocol (docs/CAPTURE.md): the phone does not move, the scene does not move, and N frames
are shot in a burst in dim light (high ISO). Frame 0 is the noisy input; the clean reference is
the average of the OTHER frames after sub-pixel alignment, so its noise is independent of the
input's and about sqrt(N-1) times smaller. This is the same idea SIDD used for its ground truth
(Abdelhamed et al., CVPR 2018), simplified.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from skimage.registration import phase_cross_correlation

from .data import save_gray16

BURST_EXTS = {".jpg", ".jpeg", ".png", ".heic", ".heif", ".tif", ".tiff"}


def _open_any(path: Path) -> np.ndarray:
    if path.suffix.lower() in (".heic", ".heif"):
        try:
            from pillow_heif import register_heif_opener

            register_heif_opener()
        except ImportError as e:
            raise ImportError("pip install pillow-heif to read HEIC files") from e
    with Image.open(path) as im:
        from PIL import ImageOps

        im = ImageOps.exif_transpose(im)
        return np.asarray(im.convert("L"), dtype=np.float32) / 255.0


def build_pair(frames: list[np.ndarray], max_shift: float = 4.0) -> dict:
    """Align frames 1..N-1 to frame 0 and average them. Frames shifted more than max_shift pixels
    (the phone moved) are dropped."""
    ref = frames[0]
    kept, shifts = [], []
    for f in frames[1:]:
        shift, _, _ = phase_cross_correlation(ref, f, upsample_factor=10)
        if np.hypot(*shift) > max_shift:
            continue
        kept.append(ndi.shift(f, shift, order=1, mode="reflect"))
        shifts.append([float(s) for s in shift])
    if len(kept) < 4:
        raise ValueError(f"only {len(kept)} usable frames (need >= 4): did the phone move?")
    clean = np.mean(kept, axis=0).astype(np.float32)
    m = 16  # ignore borders touched by the shifts
    resid = (ref - clean)[m:-m, m:-m]
    return {
        "noisy": ref,
        "clean": clean,
        "n_frames": len(kept),
        "shifts": shifts,
        "noise_std_255": float(resid.std() * 255),
    }


def crops(img_pair: dict, size: int, n: int, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    h, w = img_pair["noisy"].shape
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        y, x = int(rng.integers(16, h - size - 16)), int(rng.integers(16, w - size - 16))
        out.append(
            (
                img_pair["noisy"][y : y + size, x : x + size],
                img_pair["clean"][y : y + size, x : x + size],
            )
        )
    return out


def phone_dataset(
    burst_root: str | Path,
    out_dir: str | Path,
    size: int = 512,
    crops_per_scene: int = 3,
    downscale: int = 1,
) -> list[dict]:
    """burst_root/<scene>/<frames>. Writes <scene>_<k>_noisy.png / _clean.png (16-bit)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    log = []
    for scene in sorted(p for p in Path(burst_root).iterdir() if p.is_dir()):
        files = sorted(f for f in scene.iterdir() if f.suffix.lower() in BURST_EXTS)
        if len(files) < 5:
            print(f"skip {scene.name}: {len(files)} frames (need >= 5)")
            continue
        frames = [_open_any(f) for f in files]
        if downscale > 1:
            frames = [f[::downscale, ::downscale].copy() for f in frames]
        try:
            pair = build_pair(frames)
        except ValueError as e:
            print(f"skip {scene.name}: {e}")
            continue
        for k, (n_img, c_img) in enumerate(crops(pair, size, crops_per_scene, seed=len(log))):
            save_gray16(n_img, out / f"{scene.name}_{k}_noisy.png")
            save_gray16(c_img, out / f"{scene.name}_{k}_clean.png")
        rec = {
            "scene": scene.name,
            "frames": len(files),
            "used": pair["n_frames"],
            "noise_std_255": pair["noise_std_255"],
        }
        log.append(rec)
        print(rec)
    (out / "capture_log.json").write_text(json.dumps(log, indent=2))
    return log


def sidd_dataset(
    sidd_root: str | Path,
    out_dir: str | Path,
    size: int = 512,
    n_per_scene: int = 2,
    max_scenes: int | None = None,
) -> int:
    """SIDD-Small sRGB: <root>/Data/<scene>/{NOISY,GT}_SRGB_010.PNG -> grayscale crops."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    scenes = sorted(
        p for p in Path(sidd_root).rglob("*") if p.is_dir() and any(p.glob("NOISY_SRGB_*.PNG"))
    )
    n = 0
    for i, scene in enumerate(scenes[:max_scenes]):
        noisy_f = sorted(scene.glob("NOISY_SRGB_*.PNG"))[0]
        gt_f = sorted(scene.glob("GT_SRGB_*.PNG"))[0]
        pair = {"noisy": _open_any(noisy_f), "clean": _open_any(gt_f)}
        for k, (a, b) in enumerate(crops(pair, size, n_per_scene, seed=i)):
            save_gray16(a, out / f"{scene.name}_{k}_noisy.png")
            save_gray16(b, out / f"{scene.name}_{k}_clean.png")
            n += 1
    print(f"wrote {n} SIDD pairs -> {out}")
    return n


def _polyu_partner(noisy: Path) -> Path | None:
    """PolyU names noisy crops '*Real.JPG' and references '*mean.JPG' (case varies)."""
    stem = noisy.stem
    i = stem.lower().rfind("real")
    if i < 0:
        return None
    for word in ("mean", "Mean", "MEAN"):
        for ext in (noisy.suffix, noisy.suffix.lower(), noisy.suffix.upper()):
            cand = noisy.with_name(stem[:i] + word + stem[i + 4 :] + ext)
            if cand.exists():
                return cand
    return None


def polyu_dataset(polyu_root: str | Path, out_dir: str | Path) -> int:
    """PolyU real-noise benchmark (Xu et al., arXiv:1804.02603): the 512x512 crops in
    CroppedImages/, noisy '*Real' paired with the '*mean' reference (average of many shots of the
    same static scene). Converted to grayscale 16-bit PNG pairs."""
    root = Path(polyu_root)
    crops_dir = next((p for p in root.rglob("CroppedImages") if p.is_dir()), root)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    for noisy_f in sorted(crops_dir.rglob("*")):
        is_image = noisy_f.suffix.lower() in (".jpg", ".jpeg", ".png")
        if not is_image or "real" not in noisy_f.stem.lower():
            continue
        ref = _polyu_partner(noisy_f)
        if ref is None:
            print(f"no reference for {noisy_f.name}, skipped")
            continue
        i = noisy_f.stem.lower().rfind("real")
        name = noisy_f.stem[:i].rstrip("_-") or noisy_f.stem
        save_gray16(_open_any(noisy_f), out / f"{name}_noisy.png")
        save_gray16(_open_any(ref), out / f"{name}_clean.png")
        n += 1
    print(f"wrote {n} PolyU pairs -> {out}")
    return n
