#!/usr/bin/env bash
# Step 16 (~2h45 on an M-series Mac, resumable, keeps the Mac awake). Log: logs/run_step16.log
#  1. real camera noise (PolyU) + sigma 90 added to the ORIGINAL models' evaluation  (~25 min)
#  2. the WIDE run: denoisers, combiner and routers all trained on sigma <= 75        (~2h)
#  3. evaluation of the wide run -> results_wide/                                     (~25 min)
#   cd ~/Downloads/UncertainDenoise && bash scripts/run_step16.sh
set -euo pipefail
if [ -z "${CAFFEINATED:-}" ] && command -v caffeinate >/dev/null; then
  CAFFEINATED=1 exec caffeinate -i bash "$0" "$@"
fi
cd "$(dirname "$0")/.."
mkdir -p logs
exec > >(tee -a logs/run_step16.log) 2>&1
source .venv/bin/activate
export PYTHONUNBUFFERED=1  # show progress in the log as it happens
echo "== start $(date)"
[ -d data/polyu_pairs ] || bash scripts/get_polyu.sh
if [ ! -f results/.step16_done ]; then
  python scripts/evaluate.py && touch results/.step16_done
fi
echo "== part 1 done $(date): results/ now includes PolyU and sigma 90"
for s in 0 1 2 3 4; do
  [ -f "runs_wide/light_s$s/final.pt" ] || python scripts/train.py \
    --config configs/base.yaml configs/light.yaml configs/wide.yaml \
    --runs-dir runs_wide --run "light_s$s" --set "train.seed=$s"
done
[ -f runs_wide/heavy/final.pt ] || python scripts/train.py \
  --config configs/base.yaml configs/heavy.yaml configs/wide.yaml --runs-dir runs_wide --run heavy
[ -f runs_wide/handcrafted/combiner.pkl ] || python scripts/fit_handcrafted.py \
  --config configs/base.yaml configs/wide.yaml --out runs_wide/handcrafted --sigmas 15 25 50 70
[ -f runs_wide/router/best.pt ] || python scripts/train_router.py \
  --config configs/base.yaml configs/wide.yaml --runs-dir runs_wide --run router
[ -f runs_wide/router_nounc/best.pt ] || python scripts/train_router.py \
  --config configs/base.yaml configs/wide.yaml configs/router_nounc.yaml --runs-dir runs_wide --run router_nounc
python scripts/evaluate.py --config configs/base.yaml configs/wide.yaml --out results_wide --runs-dir runs_wide
echo "STEP16_OK $(date)"
