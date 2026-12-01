"""Denoising quality and uncertainty of the FMD models on uniformly imaged test images (Step 19).

python scripts/evaluate_fmd.py                 # -> results_fmd/
"""

import _cli

from udenoise.config import resolve
from udenoise.fmd_eval import evaluate_fmd


def main() -> None:
    p = _cli.parser(__doc__, configs=("configs/fmd.yaml",))
    p.add_argument("--out", default="results_fmd")
    args = p.parse_args()
    res = evaluate_fmd(_cli.load(args), resolve(args.out))
    print(res["denoising"].pivot_table(index=["cond", "frames"], columns="method", values="psnr")
          .round(2).to_string())
    u = res["uncertainty"]
    print(u.pivot_table(index=["cond", "frames"], columns=["model", "source"],
                        values="spearman_patch").round(2).to_string())
    print(f"results -> {resolve(args.out)}")


if __name__ == "__main__":
    main()
