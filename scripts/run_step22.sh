#!/usr/bin/env bash
# Step 22 (~5 h on an M-series Mac, resumable, keeps the Mac awake). Log: logs/run_step22.log
# Leave one microscope out x 3 seeds: 8 new denoisers (~22 min each), denoising checks and the
# re-imaging study for each. Seed 0 of every fold finishes first (~1 h 45), then seeds 1 and 2.
#   cd ~/Downloads/UncertainDenoise && bash scripts/run_step22.sh
set -euo pipefail
export PYTHONUNBUFFERED=1
if [ -z "${CAFFEINATED:-}" ] && command -v caffeinate >/dev/null; then
  CAFFEINATED=1 exec caffeinate -i bash "$0" "$@"
fi
cd "$(dirname "$0")/.."
mkdir -p logs
exec > >(tee -a logs/run_step22.log) 2>&1
source .venv/bin/activate
echo "== start $(date)"
[ -f data/fmd/index.json ] || bash scripts/get_fmd.sh
python scripts/lomo.py
echo "STEP22_OK $(date)"
