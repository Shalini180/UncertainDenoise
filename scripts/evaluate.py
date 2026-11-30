"""Evaluate denoising, uncertainty and routing on all available test sets, then draw figures.

python scripts/evaluate.py                    # -> results/
python scripts/evaluate.py --out results_quick \
    --set "data.test_sets=[{name: Set12, kind: synthetic, dir: data/Set12, sigmas: [25]}]"
"""

import _cli

from udenoise.config import resolve
from udenoise.evaluate import evaluate
from udenoise.figures import make_all


def main() -> None:
    p = _cli.parser(__doc__)
    p.add_argument("--out", default="results")
    p.add_argument("--runs-dir", default="runs")
    p.add_argument("--figures-only", action="store_true")
    args = p.parse_args()
    out = resolve(args.out)
    if not args.figures_only:
        evaluate(_cli.load(args), out)
    for f in make_all(out, resolve(args.runs_dir)):
        print(f"figure -> {f}")


if __name__ == "__main__":
    main()
