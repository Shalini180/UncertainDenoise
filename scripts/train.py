"""Train one denoiser.

python scripts/train.py --config configs/base.yaml configs/light.yaml --run light_s0 \
    --set train.seed=0
python scripts/train.py --config configs/base.yaml configs/heavy.yaml --run heavy
"""

import _cli

from udenoise.config import resolve
from udenoise.train import train


def main() -> None:
    p = _cli.parser(__doc__)
    p.add_argument("--run", required=True, help="run name; output in runs/<name>/")
    p.add_argument("--runs-dir", default="runs")
    args = p.parse_args()
    print(train(_cli.load(args), resolve(args.runs_dir) / args.run))


if __name__ == "__main__":
    main()
