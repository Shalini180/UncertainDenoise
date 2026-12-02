"""Step 27: know before you adapt. Forecast, from pilot frames and without ground truth, how
much light adaptive re-imaging will save on each image, and allocate the light in one pass.

python scripts/forecast.py                  # runs every network of Step 22 (and Step 20 edge)
python scripts/forecast.py --summary-only   # tables from results_forecast/runs/*.csv
"""

import _cli
import pandas as pd

from udenoise.config import resolve
from udenoise.forecast import report


def show(title, df):
    print(f"\n== {title}")
    with pd.option_context("display.width", 250, "display.max_rows", 300,
                           "display.max_columns", 40):
        print(df.round(3).to_string())


def main() -> None:
    p = _cli.parser(__doc__, configs=("configs/fmd.yaml",))
    p.add_argument("--runs-dir", default="runs_lomo")
    p.add_argument("--lomo-dir", default="results_lomo")
    p.add_argument("--out", default="results_forecast")
    p.add_argument("--summary-only", action="store_true")
    args = p.parse_args()
    cfg = _cli.load(args)
    out = resolve(args.out)
    if args.summary_only:
        fdf = pd.read_csv(out / "forecast.csv")
    else:
        from udenoise.forecast_run import run_forecast

        fdf = run_forecast(cfg, out, args.runs_dir, args.lomo_dir)
    if fdf.empty:
        raise SystemExit("no finished runs yet")
    t = report(fdf, read_csv=lambda f: pd.read_csv(resolve(f)))
    t["realized"].to_csv(out / "realized.csv", index=False)
    show("decay exponent alpha per network", t["alpha"])
    show("forecast vs realized light saving (expected reduction, 12 rounds): Spearman",
         t["quality_er"].pivot(index="forecast", columns="images", values="spearman"))
    show("forecast vs realized light saving (greedy oracle): Spearman",
         t["quality_oracle"].pivot(index="forecast", columns="images", values="spearman"))
    show("mean forecast and realized saving per group", t["forecast_vs_real"])
    show("gain over even imaging (dB) per policy", t["policy_gain"])
    show("light saved per policy", t["policy_saving"])
    show("adapt only when the forecast says so (threshold fitted on familiar microscopes), "
         "held-out microscopes", t["switch"])


if __name__ == "__main__":
    main()
