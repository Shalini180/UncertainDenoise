"""Routing selectivity against noise level for evaluation runs trained on different ranges.

python scripts/compare_runs.py results:55 results_wide:75 --out docs/figures/training_edge.png

Each argument is <results directory>:<top of that run's training σ range>.
"""

import argparse

from udenoise.config import resolve
from udenoise.figures import edge_figure


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("runs", nargs="+", metavar="DIR:SIGMA_MAX")
    p.add_argument("--out", default="docs/figures/training_edge.png")
    args = p.parse_args()
    runs = {}
    for item in args.runs:
        d, edge = item.rsplit(":", 1)
        runs[f"trained σ ≤ {edge}"] = (resolve(d), float(edge))
    out = resolve(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    edge_figure(runs, out)
    print(f"figure -> {out}")


if __name__ == "__main__":
    main()
