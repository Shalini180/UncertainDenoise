"""Where to spend the light: adaptive re-imaging study on FMD (Step 20).

python scripts/acquisition_study.py                  # -> results_acq/ (tables + figures)
python scripts/acquisition_study.py --figures-only   # redraw figures from the CSVs
"""

import _cli
import pandas as pd

from udenoise.config import resolve
from udenoise.figures import acquisition_figures


def main() -> None:
    p = _cli.parser(__doc__, configs=("configs/fmd.yaml",))
    p.add_argument("--out", default="results_acq")
    p.add_argument("--figures-only", action="store_true")
    args = p.parse_args()
    out = resolve(args.out)
    if not args.figures_only:
        from udenoise.fmd_acq import run_study

        run_study(_cli.load(args), out)
    s = pd.read_csv(out / "summary.csv")
    cols = ["cond", "signal", "gain_vs_uniform_end", "gain_end_ci_lo", "gain_end_ci_hi",
            "beats_uniform_share", "light_saving", "selectivity_round1", "selectivity"]
    with pd.option_context("display.width", 200):
        print(s[cols].round(3).to_string(index=False))
    for f in acquisition_figures(out):
        print(f"figure -> {f}")


if __name__ == "__main__":
    main()
