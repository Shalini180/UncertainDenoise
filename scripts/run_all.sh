#!/usr/bin/env bash
# Full pipeline on the real data. Roughly 1h45 on an M-series Mac (mostly the heavy model).
# Progress is written to logs/run_all.log; finished runs are skipped if you start it again.
#   cd ~/Downloads/UncertainDenoise && bash scripts/run_all.sh
set -euo pipefail
# keep the Mac awake while this runs (macOS caffeinate); re-executes itself once
if [ -z "${CAFFEINATED:-}" ] && command -v caffeinate >/dev/null; then
  CAFFEINATED=1 exec caffeinate -i bash "$0" "$@"
fi
cd "$(dirname "$0")/.."
mkdir -p logs
exec > >(tee -a logs/run_all.log) 2>&1
source .venv/bin/activate
export PYTHONUNBUFFERED=1  # show progress in the log as it happens
echo "== start $(date)"
for s in 0 1 2 3 4; do
  if [ -f "runs/light_s$s/final.pt" ]; then echo "light_s$s done, skipping"; continue; fi
  python scripts/train.py --config configs/base.yaml configs/light.yaml --run "light_s$s" --set "train.seed=$s"
done
if [ ! -f runs/heavy/final.pt ]; then
  python scripts/train.py --config configs/base.yaml configs/heavy.yaml --run heavy
fi
python scripts/fit_handcrafted.py
python scripts/evaluate.py
echo "RUN_ALL_OK $(date)"
