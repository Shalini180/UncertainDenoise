#!/usr/bin/env bash
# Step 20 (~45 min on an M-series Mac, resumable, keeps the Mac awake). Log: logs/run_step20.log
#  1. gain network for the main microscopy denoiser                                (~10 min)
#  2. re-imaging study: 7 signals x 12 rounds on familiar, unseen and beyond-range
#     conditions, uniform imaging for comparison -> results_acq/                     (~30 min)
#   cd ~/Downloads/UncertainDenoise && bash scripts/run_step20.sh
set -euo pipefail
if [ -z "${CAFFEINATED:-}" ] && command -v caffeinate >/dev/null; then
  CAFFEINATED=1 exec caffeinate -i bash "$0" "$@"
fi
cd "$(dirname "$0")/.."
mkdir -p logs
exec > >(tee -a logs/run_step20.log) 2>&1
source .venv/bin/activate
export PYTHONUNBUFFERED=1  # show progress in the log as it happens
echo "== start $(date)"
[ -f runs_fmd/main/final.pt ] && [ -f runs_fmd/edge/final.pt ] || bash scripts/run_step19.sh
[ -f runs_fmd/gain_net/best.pt ] || python scripts/train_gain_fmd.py
python scripts/acquisition_study.py
echo "STEP20_OK $(date)"
