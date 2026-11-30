#!/usr/bin/env bash
# Whole pipeline on a tiny stand-in dataset in a few minutes. Checks the CODE, not the science.
set -euo pipefail
cd "$(dirname "$0")/.."
python scripts/make_smoke_data.py data_smoke
SET=("data.train_dir=data_smoke/Train" "data.n_val=4"
     "data.test_sets=[{name: SmokeTest, kind: synthetic, dir: data_smoke/Test, sigmas: [25, 70]}]"
     "eval.light_models=[runs_smoke/light_s0/final.pt, runs_smoke/light_s1/final.pt]"
     "eval.heavy_model=runs_smoke/heavy/final.pt" "eval.combiner=runs_smoke/handcrafted/combiner.pkl")
for s in 0 1; do
  python scripts/train.py --config configs/base.yaml configs/light.yaml configs/smoke.yaml \
    --run "light_s$s" --runs-dir runs_smoke --set "${SET[@]}" "train.seed=$s"
done
python scripts/train.py --config configs/base.yaml configs/heavy.yaml configs/smoke.yaml \
  --run heavy --runs-dir runs_smoke --set "${SET[@]}"
python scripts/fit_handcrafted.py --out runs_smoke/handcrafted --set "${SET[@]}"
python scripts/evaluate.py --out results_smoke --runs-dir runs_smoke --set "${SET[@]}"
echo "smoke test passed: see results_smoke/ (numbers are meaningless)"
