#!/usr/bin/env bash
# Step 19 (~1h on an M-series Mac, resumable, keeps the Mac awake). Log: logs/run_step19.log
#  1. main microscopy denoiser, trained on 1-16 frames per patch                (~25 min)
#  2. edge denoiser, trained on 2-16 frames: single frames are beyond its range  (~25 min)
#  3. evaluation on held-out and never-seen microscopes -> results_fmd/          (~15 min)
#   cd ~/Downloads/UncertainDenoise && bash scripts/run_step19.sh
set -euo pipefail
if [ -z "${CAFFEINATED:-}" ] && command -v caffeinate >/dev/null; then
  CAFFEINATED=1 exec caffeinate -i bash "$0" "$@"
fi
cd "$(dirname "$0")/.."
mkdir -p logs
exec > >(tee -a logs/run_step19.log) 2>&1
source .venv/bin/activate
export PYTHONUNBUFFERED=1  # show progress in the log as it happens
echo "== start $(date)"
[ -f data/fmd/index.json ] || bash scripts/get_fmd.sh
[ -f runs_fmd/main/final.pt ] || python scripts/train_fmd.py --run main
[ -f runs_fmd/edge/final.pt ] || python scripts/train_fmd.py --run edge \
  --set "fmd_train.count_range=[2, 16]" "fmd_train.val_counts=[2, 4, 8]"
python scripts/evaluate_fmd.py
echo "STEP19_OK $(date)"
