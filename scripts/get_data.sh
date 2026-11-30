#!/usr/bin/env bash
# Download the standard grayscale denoising sets from the official DnCNN repository
# (Zhang et al., IEEE TIP 2017): Train400 for training, Set12 and BSD68 for testing.
set -euo pipefail
cd "$(dirname "$0")/.."
[ -d ref_dncnn ] || git clone --depth 1 https://github.com/cszn/DnCNN.git ref_dncnn
mkdir -p data
for name in Train400 Set12 BSD68; do
  src=$(find ref_dncnn -type d -name "$name" | head -n 1)
  if [ -z "$src" ]; then echo "could not find $name in ref_dncnn"; exit 1; fi
  rm -rf "data/$name" && cp -R "$src" "data/$name"
  echo "$name: $(ls "data/$name" | wc -l | tr -d ' ') images  <- $src"
done
