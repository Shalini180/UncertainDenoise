#!/usr/bin/env bash
# Re-run only the evaluation + figures with the trained models (no retraining).
#   cd ~/Downloads/UncertainDenoise && bash scripts/reevaluate.sh
set -euo pipefail
if [ -z "${CAFFEINATED:-}" ] && command -v caffeinate >/dev/null; then
  CAFFEINATED=1 exec caffeinate -i bash "$0" "$@"
fi
cd "$(dirname "$0")/.."
mkdir -p logs
exec > >(tee logs/evaluate.log) 2>&1
source .venv/bin/activate
echo "== start $(date)"
python scripts/evaluate.py "$@"
echo "EVALUATE_OK $(date)"
