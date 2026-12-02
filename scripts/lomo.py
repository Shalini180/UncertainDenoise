"""Step 22: leave one microscope out, three training seeds per fold (resumable).

python scripts/lomo.py                      # everything; -> runs_lomo/, results_lomo/
python scripts/lomo.py --seeds 0            # one seed per fold only
python scripts/lomo.py --summary-only       # tables and figure from finished runs
"""

import _cli
import pandas as pd

from udenoise.config import resolve
from udenoise.figures import lomo_figure
from udenoise.lomo import collect


def main() -> None:
    p = _cli.parser(__doc__, configs=("configs/fmd.yaml",))
    p.add_argument("--runs-dir", default="runs_lomo")
    p.add_argument("--out", default="results_lomo")
    p.add_argument("--seeds", type=int, nargs="*")
    p.add_argument("--summary-only", action="store_true")
    args = p.parse_args()
    cfg = _cli.load(args)
    out = resolve(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.summary_only:
        agg = collect(cfg, out)
    else:
        from udenoise.lomo import run_lomo

        agg = run_lomo(cfg, resolve(args.runs_dir), out, args.seeds)
    if agg.empty:
        raise SystemExit("no finished runs yet")
    cols = ["fold", "cond", "signal", "n_seeds", "gain_vs_uniform_end_mean",
            "gain_vs_uniform_end_min", "gain_vs_uniform_end_max", "light_saving_mean",
            "seeds_beating_uniform"]
    with pd.option_context("display.width", 220, "display.max_rows", 200):
        print(agg[cols].round(3).to_string(index=False))
    (out / "figures").mkdir(exist_ok=True)
    lomo_figure(pd.read_csv(out / "runs.csv"), out / "figures" / "lomo.png")
    print(f"figure -> {out / 'figures' / 'lomo.png'}")


if __name__ == "__main__":
    main()
