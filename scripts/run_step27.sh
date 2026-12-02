#!/usr/bin/env bash
# Step 27 (~30 min on an M-series Mac, resumable): know before you adapt. Log: logs/run_step27.log
# Pilot frames, label-free forecasts and one-pass allocations on every image of Step 22
# (9 networks) and Step 20's beyond-training-range network. Needs Steps 20 and 22 finished.
#   cd ~/Downloads/UncertainDenoise && bash scripts/run_step27.sh
set -euo pipefail
export PYTHONUNBUFFERED=1
if [ -z "${CAFFEINATED:-}" ] && command -v caffeinate >/dev/null; then
  CAFFEINATED=1 exec caffeinate -i bash "$0" "$@"
fi
cd "$(dirname "$0")/.."
mkdir -p logs
exec > >(tee -a logs/run_step27.log) 2>&1
source .venv/bin/activate
echo "== start $(date)"
python -m pytest -q tests/test_forecast.py tests/test_fmd_torch.py::test_forecast_end_to_end
python scripts/forecast.py
echo "STEP27_OK $(date)"
