"""Fit the handcrafted-uncertainty combiner on validation images (needs runs/light_s0).

python scripts/fit_handcrafted.py
python scripts/fit_handcrafted.py --out runs/handcrafted_wide --sigmas 15 25 50 70   # diagnostic
"""

import _cli

from udenoise.config import resolve
from udenoise.fit_handcrafted import fit


def main() -> None:
    p = _cli.parser(__doc__)
    p.add_argument("--out", default="runs/handcrafted")
    p.add_argument(
        "--sigmas",
        type=float,
        nargs="+",
        default=[15, 25, 50],
        help="noise levels of the validation images used for fitting",
    )
    args = p.parse_args()
    fit(_cli.load(args), resolve(args.out), sigmas=tuple(args.sigmas))


if __name__ == "__main__":
    main()
