"""Step 21: export the microscopy denoiser and a few real scenes for the in-browser app (app/).

Torch is not needed: checkpoints are read directly (`read_checkpoint`), batch normalisation is
folded into the convolutions (`fold_model`), and a numpy forward pass (`forward_numpy`) checks
the folded weights against the PyTorch evaluation before anything is written.

Written to app/data/ (git-ignored: it holds FMD frames, which are not redistributed here):
  model.json     folded 3x3 convolutions (HWIO, float32, base64)
  scenes.json    one entry per scene: microscope, field of view, crop, file names
  scene<i>_frames.png   the pool frames stacked vertically, 8-bit grayscale (exact)
  scene<i>_ref.png      the reference as 16 bits split over R (high byte) and G (low byte)
  check.json     the numpy model's output on scene 0 at one frame, for the app's self-test
  findings.json  the Step 20 summary numbers the app quotes
"""

from __future__ import annotations

import base64
import collections
import json
import pickle
import zipfile
from pathlib import Path

import numpy as np

from . import fmd

_DTYPES = {
    "FloatStorage": np.float32,
    "DoubleStorage": np.float64,
    "HalfStorage": np.float16,
    "LongStorage": np.int64,
    "IntStorage": np.int32,
    "BoolStorage": np.bool_,
}
BN_EPS = 1e-5


def read_checkpoint(path) -> dict:
    """Load a torch.save() zip checkpoint into numpy arrays, without importing torch."""
    z = zipfile.ZipFile(path)
    root = z.namelist()[0].split("/")[0]
    names = set(z.namelist())
    order = z.read(f"{root}/byteorder").decode() if f"{root}/byteorder" in names else "little"

    def rebuild(storage, offset, size, stride, *_):
        if not size:
            return storage[offset].copy()
        s = [st * storage.itemsize for st in stride]
        return np.lib.stride_tricks.as_strided(storage[offset:], shape=size, strides=s).copy()

    class Unpickler(pickle.Unpickler):
        def find_class(self, module, name):
            if module == "torch._utils" and name == "_rebuild_tensor_v2":
                return rebuild
            if module == "torch._utils" and name == "_rebuild_parameter":
                return lambda data, *_: data
            if module == "torch" and name in _DTYPES:
                return name
            if module == "collections" and name == "OrderedDict":
                return collections.OrderedDict
            return super().find_class(module, name)

        def persistent_load(self, pid):
            _, storage_type, key, _, _ = pid
            dt = np.dtype(_DTYPES[storage_type]).newbyteorder("<" if order == "little" else ">")
            return np.frombuffer(z.read(f"{root}/data/{key}"), dtype=dt)

    return Unpickler(z.open(f"{root}/data.pkl")).load()


def fold_model(ckpt: dict) -> dict:
    """DnCNNU state dict -> plain convolutions {w: (3, 3, in, out), b: (out,)} with BN folded in.
    body: conv+ReLU, then (conv, BN, ReLU) x (depth - 2); heads: noise (1 conv) and var (2)."""
    sd, hp = ckpt["state_dict"], ckpt["hparams"]

    def conv(prefix, bn=None):
        w = sd[f"{prefix}.weight"].astype(np.float64)  # (out, in, kh, kw)
        b = sd[f"{prefix}.bias"].astype(np.float64) if f"{prefix}.bias" in sd else np.zeros(len(w))
        if bn:
            scale = sd[f"{bn}.weight"] / np.sqrt(sd[f"{bn}.running_var"] + BN_EPS)
            w = w * scale[:, None, None, None]
            b = (b - sd[f"{bn}.running_mean"]) * scale + sd[f"{bn}.bias"]
        return {"w": np.transpose(w, (2, 3, 1, 0)).astype(np.float32), "b": b.astype(np.float32)}

    body = [conv("body.0")]
    for i in range(int(hp["depth"]) - 2):
        body.append(conv(f"body.{2 + 3 * i}", bn=f"body.{3 + 3 * i}"))
    return {
        "body": body,
        "noise": conv("noise_head"),
        "var": [conv("var_head.0"), conv("var_head.2")],
        "channels": int(hp.get("channels", 1)),
        "in_channels": int(hp.get("in_channels") or hp.get("channels", 1)),
        "logvar_clamp": [-18.0, 2.0],
    }


def conv3x3(x: np.ndarray, layer: dict) -> np.ndarray:
    """'Same' zero-padded 3x3 cross-correlation, x: (H, W, in) -> (H, W, out)."""
    h, w, _ = x.shape
    p = np.pad(x, ((1, 1), (1, 1), (0, 0)))
    out = np.broadcast_to(layer["b"], (h, w, len(layer["b"]))).astype(np.float32).copy()
    for dy in range(3):
        for dx in range(3):
            out += p[dy : dy + h, dx : dx + w, :] @ layer["w"][dy, dx]
    return out


def forward_numpy(model: dict, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """x: (H, W, in_channels) -> (denoised mean, log-variance), each (H, W)."""
    h = x.astype(np.float32)
    for layer in model["body"]:
        h = np.maximum(conv3x3(h, layer), 0.0)
    mean = x[..., 0] - conv3x3(h, model["noise"])[..., 0]
    v = np.maximum(conv3x3(h, model["var"][0]), 0.0)
    logvar = np.clip(conv3x3(v, model["var"][1])[..., 0], *model["logvar_clamp"])
    return mean, logvar


def _b64(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()


def model_json(model: dict) -> dict:
    def enc(layer):
        return {"shape": list(layer["w"].shape), "w": _b64(layer["w"]), "b": _b64(layer["b"])}

    return {
        "format": "udenoise-dncnn-hwio-f32-v1",
        "in_channels": model["in_channels"],
        "body": [enc(lay) for lay in model["body"]],
        "noise": enc(model["noise"]),
        "var": [enc(lay) for lay in model["var"]],
        "logvar_clamp": model["logvar_clamp"],
    }


def best_crop(reference: np.ndarray, size: int, patch: int) -> tuple[int, int]:
    """Top-left corner (on the patch grid) of the size x size window with the most structure."""
    h, w = reference.shape
    best, where = -1.0, (0, 0)
    for y in range(0, h - size + 1, patch):
        for x in range(0, w - size + 1, patch):
            s = float(reference[y : y + size, x : x + size].std())
            if s > best:
                best, where = s, (y, x)
    return where


def export_scenes(fc: dict, scenes: list[dict], out: Path, size: int = 256) -> list[dict]:
    """Write each scene's frames and reference as PNG files; return the manifest entries.
    PNG is used because it is lossless, decodes natively in browsers and is served as an image."""
    from PIL import Image

    from .config import resolve

    cache = resolve(fc["cache"])
    index = fmd.load_index(cache)
    patch = int(fc["patch"])
    entries = []
    for i, sc in enumerate(scenes):
        f = fmd.FOV.load(cache, index, sc["config"], str(sc["fov"]), int(fc["n_ref"]), patch,
                         int(fc["seed"]))
        y, x = best_crop(f.reference, size, patch)
        ys, xs = slice(y, y + size), slice(x, x + size)
        frames = np.asarray(f.pool._arr()[f.pool.idx][:, ys, xs])
        if frames.dtype != np.uint8:
            raise ValueError("the app expects 8-bit frames")
        ref16 = np.clip(np.round(f.reference[ys, xs] * 65535), 0, 65535).astype(np.uint16)
        rgb = np.stack([ref16 >> 8, ref16 & 255, np.zeros_like(ref16)], -1).astype(np.uint8)
        names = (f"scene{i}_frames.png", f"scene{i}_ref.png")
        Image.fromarray(frames.reshape(-1, size), mode="L").save(out / names[0], optimize=True)
        Image.fromarray(rgb, mode="RGB").save(out / names[1], optimize=True)
        entries.append(
            {
                **sc,
                "fov": str(sc["fov"]),
                "size": size,
                "frames": int(frames.shape[0]),
                "frames_png": names[0],
                "ref_png": names[1],
                "bytes": sum((out / n).stat().st_size for n in names),
                "ref_var_mean": float(f.reference_var[ys, xs].mean()),
                "crop": [int(y), int(x)],
            }
        )
    return entries


def scene_input(out: Path, entry: dict, n: int) -> tuple[np.ndarray, np.ndarray, float]:
    """Re-read a scene from its PNG files: (input (H, W, 2) at n frames everywhere, reference,
    mean reference variance), exactly as the app builds it."""
    from PIL import Image

    s, f = entry["size"], entry["frames"]
    frames = np.asarray(Image.open(out / entry["frames_png"])).reshape(f, s, s)
    rgb = np.asarray(Image.open(out / entry["ref_png"])).astype(np.uint32)
    ref = ((rgb[..., 0] << 8) | rgb[..., 1]).astype(np.float32) / 65535
    img = frames[:n].astype(np.float32).mean(0) / 255
    x = np.stack([img, np.full_like(img, 1 / np.sqrt(n))], -1)
    return x, ref, entry["ref_var_mean"]
