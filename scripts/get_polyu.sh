#!/usr/bin/env bash
# Real camera noise: PolyU benchmark (Xu, Li, Liang, Zhang, Zhang, arXiv:1804.02603, 2018).
# 100 crops of 512x512; references are the mean of many shots of the same static scene.
# Please read ref_polyu/License.txt (printed below) and cite the paper.
set -euo pipefail
cd "$(dirname "$0")/.."
[ -d ref_polyu ] || git clone --depth 1 https://github.com/csjunxu/PolyU-Real-World-Noisy-Images-Dataset.git ref_polyu
echo "----- PolyU License.txt -----"; cat ref_polyu/License.txt 2>/dev/null || echo "(no License.txt found)"; echo "-----------------------------"
source .venv/bin/activate
python scripts/make_polyu_pairs.py ref_polyu data/polyu_pairs
