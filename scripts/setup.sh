#!/usr/bin/env bash
# One-time setup on your Mac: virtual env, packages, data, tests, smoke test.
# Everything is also written to logs/setup.log so it can be checked afterwards.
#   cd ~/Downloads/UncertainDenoise && bash scripts/setup.sh
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
exec > >(tee logs/setup.log) 2>&1
echo "== $(date) | $(sw_vers -productVersion 2>/dev/null || uname -a) | $(uname -m)"
PY=${PYTHON:-python3}
echo "== python: $($PY --version)"
[ -d .venv ] || $PY -m venv .venv
source .venv/bin/activate
python -m pip install --quiet --upgrade pip
echo "== installing packages (torch is ~100 MB, takes a few minutes)"
python -m pip install --quiet -r requirements.txt
python -m pip install --quiet -e .
python -c "import torch; print('== torch', torch.__version__, '| MPS available:', torch.backends.mps.is_available())"
echo "== downloading Train400 / Set12 / BSD68"
bash scripts/get_data.sh
echo "== unit tests"
python -m pytest -q
echo "== smoke test (whole pipeline on a tiny dataset)"
bash scripts/smoke_test.sh
echo "SETUP_OK $(date)"
