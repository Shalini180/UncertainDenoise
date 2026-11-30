"""Optional: grayscale crops from SIDD-Small (sRGB), downloaded from the SIDD website.

python scripts/make_sidd_pairs.py ~/Downloads/SIDD_Small_sRGB_Only data/sidd_pairs --max-scenes 40
"""

import argparse

from udenoise.realnoise import sidd_dataset


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sidd_root")
    p.add_argument("out")
    p.add_argument("--size", type=int, default=512)
    p.add_argument("--per-scene", type=int, default=2)
    p.add_argument("--max-scenes", type=int, default=None)
    a = p.parse_args()
    sidd_dataset(a.sidd_root, a.out, a.size, a.per_scene, a.max_scenes)


if __name__ == "__main__":
    main()
