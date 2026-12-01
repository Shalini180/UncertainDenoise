"""Train the gain router (needs the trained light_s0 and heavy models).

python scripts/train_router.py --run router
python scripts/train_router.py --run router_nounc \
    --config configs/base.yaml configs/router_nounc.yaml
"""

import _cli

from udenoise.config import resolve
from udenoise.router import train_router


def main() -> None:
    p = _cli.parser(__doc__)
    p.add_argument("--run", required=True)
    p.add_argument("--runs-dir", default="runs")
    args = p.parse_args()
    print(train_router(_cli.load(args), resolve(args.runs_dir) / args.run))


if __name__ == "__main__":
    main()
