#!/usr/bin/env bash
# Real fluorescence microscopy noise: FMD (Zhang et al., CVPR 2019). The data sit on Google Drive;
# the file IDs come from the authors' download script (github.com/yinhaoz/denoising-fluorescence),
# but their wget confirm-token trick no longer works with Google Drive, so each archive is fetched
# with gdown instead and checked before extraction. 12 configurations, several GB.
# Safe to re-run: finished configurations are skipped.
# If Google Drive refuses a file (quota), open the printed link in a browser, save the .tar into
# ref_fmd/denoising/dataset/, and run this script again: it extracts tars found there.
set -euo pipefail
cd "$(dirname "$0")/.."
if [ -f data/fmd/index.json ]; then echo "data/fmd/index.json exists; nothing to do"; exit 0; fi
[ -d ref_fmd ] || git clone --depth 1 https://github.com/yinhaoz/denoising-fluorescence.git ref_fmd
SCRIPT=$(find ref_fmd -name download_dataset.sh | head -1)
[ -n "$SCRIPT" ] || { echo "download_dataset.sh not found in ref_fmd"; exit 1; }
DS=ref_fmd/denoising/dataset
mkdir -p "$DS"
source .venv/bin/activate
python -c "import gdown" 2>/dev/null || pip install -q gdown

CONFIGS="Confocal_BPAE_B Confocal_BPAE_G Confocal_BPAE_R Confocal_FISH Confocal_MICE
TwoPhoton_BPAE_B TwoPhoton_BPAE_G TwoPhoton_BPAE_R TwoPhoton_MICE
WideField_BPAE_B WideField_BPAE_G WideField_BPAE_R"
failed=""
for c in $CONFIGS; do
  if [ -d "$DS/$c" ]; then echo "== $c: already extracted"; continue; fi
  id=$(sed -n "s/^${c}=\([0-9A-Za-z_-]*\).*/\1/p" "$SCRIPT" | head -1)
  [ -n "$id" ] || { echo "== $c: no Google Drive id in $SCRIPT"; failed="$failed $c"; continue; }
  tarf="$DS/$c.tar"
  for attempt in 1 2 3; do
    if [ -f "$tarf" ] && tar -tf "$tarf" >/dev/null 2>&1; then break; fi
    rm -f "$tarf"
    echo "== $c: downloading (attempt $attempt)"
    python -m gdown "https://drive.google.com/uc?id=$id" -O "$tarf" || true
  done
  if [ -f "$tarf" ] && tar -tf "$tarf" >/dev/null 2>&1; then
    echo "== $c: extracting"
    tar -xf "$tarf" -C "$DS" && rm -f "$tarf"
  else
    rm -f "$tarf"
    echo "== $c: FAILED. Download it in a browser and save it as $tarf:"
    echo "   https://drive.google.com/uc?export=download&id=$id"
    failed="$failed $c"
  fi
done
[ -z "$failed" ] || { echo "missing:$failed  (re-run this script after fixing them)"; exit 1; }

echo "----- licence / terms files shipped with the data -----"
find ref_fmd -maxdepth 3 \( -iname "*licen*" -o -iname "readme*" \) | while read -r f; do
  echo "== $f"; head -20 "$f"
done
echo "-----"
python scripts/prepare_fmd.py ref_fmd data/fmd
