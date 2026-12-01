"""PolyU real-noise benchmark -> grayscale test pairs (see scripts/get_polyu.sh).

python scripts/make_polyu_pairs.py ref_polyu data/polyu_pairs
"""

import argparse

from udenoise.realnoise import polyu_dataset


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("polyu_root")
    p.add_argument("out")
    a = p.parse_args()
    if polyu_dataset(a.polyu_root, a.out) == 0:
        raise SystemExit("no pairs found: check the folder layout of the PolyU download")


if __name__ == "__main__":
    main()
