#!/usr/bin/env bash
# Step 14 diagnostic (~20 min): is the sigma=70 routing collapse about exposure?
# Same denoisers; only the router and the handcrafted combiner see stronger noise.
#   cd ~/Downloads/UncertainDenoise && bash scripts/run_wide.sh
set -euo pipefail
if [ -z "${CAFFEINATED:-}" ] && command -v caffeinate >/dev/null; then
  CAFFEINATED=1 exec caffeinate -i bash "$0" "$@"
fi
cd "$(dirname "$0")/.."
mkdir -p logs
exec > >(tee -a logs/run_wide.log) 2>&1
source .venv/bin/activate
export PYTHONUNBUFFERED=1  # show progress in the log as it happens
echo "== start $(date)"
[ -f runs/handcrafted_wide/combiner.pkl ] || \
  python scripts/fit_handcrafted.py --out runs/handcrafted_wide --sigmas 15 25 50 70
[ -f runs/router_nounc_wide/best.pt ] || python scripts/train_router.py --run router_nounc_wide \
  --config configs/base.yaml configs/router_wide.yaml
python scripts/evaluate.py
echo "RUN_WIDE_OK $(date)"
