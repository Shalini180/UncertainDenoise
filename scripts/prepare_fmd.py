"""Cache the FMD frames found under a folder as one .npy per field of view; print a summary.

python scripts/prepare_fmd.py ref_fmd data/fmd
"""

import argparse

from udenoise.config import resolve
from udenoise.fmd import _fov_key, build_cache


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", help="folder containing <config>/raw/<fov>/ frame folders")
    p.add_argument("cache", help="output folder for the .npy cache and index.json")
    args = p.parse_args()
    index = build_cache(resolve(args.root), resolve(args.cache))
    n = sum(len(f) for f in index["configs"].values())
    if n == 0:
        raise SystemExit(f"no <config>/raw/<fov>/ frame folders under {args.root}: check download")
    for config, fovs in index["configs"].items():
        e = next(iter(fovs.values()))
        bits = 16 if e["scale"] == 65535 else 8
        names = ", ".join(sorted(fovs, key=_fov_key))
        print(f"{config:22s} {len(fovs):3d} FOVs x {e['frames']} frames, "
              f"{e['height']}x{e['width']}, {bits}-bit  [{names}]")
    print(f"FMD_OK {len(index['configs'])} configurations, {n} fields of view -> {args.cache}")


if __name__ == "__main__":
    main()
