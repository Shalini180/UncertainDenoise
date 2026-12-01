"""Train a microscopy denoiser with learned variance on FMD (Part 2, Step 19).

python scripts/train_fmd.py --run main
python scripts/train_fmd.py --run edge \
    --set "fmd_train.count_range=[2, 16]" "fmd_train.val_counts=[2, 4, 8]"
"""

import _cli

from udenoise.config import resolve
from udenoise.fmd_train import train_fmd


def main() -> None:
    p = _cli.parser(__doc__, configs=("configs/fmd.yaml",))
    p.add_argument("--run", required=True, help="run name; output in runs_fmd/<name>/")
    p.add_argument("--runs-dir", default="runs_fmd")
    args = p.parse_args()
    print(train_fmd(_cli.load(args), resolve(args.runs_dir) / args.run))


if __name__ == "__main__":
    main()
