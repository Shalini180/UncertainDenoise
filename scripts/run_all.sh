#!/usr/bin/env bash
# Full pipeline on the real data. Roughly 1-2 hours on an M-series Mac (mostly the heavy model).
set -euo pipefail
cd "$(dirname "$0")/.."
for s in 0 1 2 3 4; do
  python scripts/train.py --config configs/base.yaml configs/light.yaml --run "light_s$s" --set "train.seed=$s"
done
python scripts/train.py --config configs/base.yaml configs/heavy.yaml --run heavy
python scripts/fit_handcrafted.py
python scripts/evaluate.py
