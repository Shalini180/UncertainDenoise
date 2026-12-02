#!/usr/bin/env bash
# Step 12 experiment: train the gain router with and without the uncertainty input, then
# re-run the evaluation. About 30-40 min on an M-series Mac. Log: logs/run_router.log
#   cd ~/Downloads/UncertainDenoise && bash scripts/run_router.sh
set -euo pipefail
if [ -z "${CAFFEINATED:-}" ] && command -v caffeinate >/dev/null; then
  CAFFEINATED=1 exec caffeinate -i bash "$0" "$@"
fi
cd "$(dirname "$0")/.."
mkdir -p logs
exec > >(tee -a logs/run_router.log) 2>&1
source .venv/bin/activate
export PYTHONUNBUFFERED=1  # show progress in the log as it happens
echo "== start $(date)"
[ -f runs/router/best.pt ] || python scripts/train_router.py --run router
[ -f runs/router_nounc/best.pt ] || python scripts/train_router.py --run router_nounc \
  --config configs/base.yaml configs/router_nounc.yaml
python scripts/evaluate.py
echo "RUN_ROUTER_OK $(date)"
