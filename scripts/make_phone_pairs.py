"""Build real-noise pairs from your phone bursts (see docs/CAPTURE.md).

    python scripts/make_phone_pairs.py data/phone_bursts data/phone_pairs
Folder layout: data/phone_bursts/<scene_name>/<10-30 frames>.jpg|heic
"""

import argparse

from udenoise.realnoise import phone_dataset


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bursts")
    p.add_argument("out")
    p.add_argument("--size", type=int, default=512)
    p.add_argument("--crops", type=int, default=3)
    p.add_argument("--downscale", type=int, default=1)
    a = p.parse_args()
    phone_dataset(a.bursts, a.out, a.size, a.crops, a.downscale)


if __name__ == "__main__":
    main()
