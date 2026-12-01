"""Train the gain network: predicts how much one more frame would improve each patch (Step 20).

python scripts/train_gain_fmd.py              # -> runs_fmd/gain_net/
"""

import _cli

from udenoise.config import resolve
from udenoise.fmd_acq import train_gain_net


def main() -> None:
    p = _cli.parser(__doc__, configs=("configs/fmd.yaml",))
    p.add_argument("--run", default="gain_net")
    p.add_argument("--runs-dir", default="runs_fmd")
    args = p.parse_args()
    print(train_gain_net(_cli.load(args), resolve(args.runs_dir) / args.run))


if __name__ == "__main__":
    main()
