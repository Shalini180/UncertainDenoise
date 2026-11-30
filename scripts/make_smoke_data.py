"""Tiny stand-in dataset from scikit-image's bundled photos, ONLY for the smoke test.

python scripts/make_smoke_data.py data_smoke
"""

import sys
from pathlib import Path

import numpy as np
from skimage import color, data

from udenoise.data import save_gray16


def main() -> None:
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "data_smoke")
    imgs = []
    for n in [
        "camera",
        "coins",
        "moon",
        "astronaut",
        "coffee",
        "chelsea",
        "brick",
        "grass",
        "gravel",
        "page",
        "text",
    ]:
        a = getattr(data, n)()
        a = color.rgb2gray(a) if a.ndim == 3 else a / 255.0
        imgs.append((n, a.astype(np.float32)))
    k = 0
    for n, a in imgs:  # 180x180 tiles for training
        for y in range(0, a.shape[0] - 180 + 1, 180):
            for x in range(0, a.shape[1] - 180 + 1, 180):
                save_gray16(a[y : y + 180, x : x + 180], out / "Train" / f"{n}_{k:03d}.png")
                k += 1
    for n, a in imgs[:4]:
        save_gray16(a[:256, :256], out / "Test" / f"{n}.png")
    print(f"{k} training tiles, 4 test images -> {out}")


if __name__ == "__main__":
    main()
