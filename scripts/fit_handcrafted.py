"""Fit the handcrafted-uncertainty combiner on validation images (needs runs/light_s0).

python scripts/fit_handcrafted.py
"""

import _cli

from udenoise.config import resolve
from udenoise.fit_handcrafted import fit


def main() -> None:
    p = _cli.parser(__doc__)
    p.add_argument("--out", default="runs/handcrafted")
    args = p.parse_args()
    fit(_cli.load(args), resolve(args.out))


if __name__ == "__main__":
    main()
