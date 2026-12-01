#!/usr/bin/env bash
# Real fluorescence microscopy noise: FMD (Zhang et al., CVPR 2019), fetched with the dataset
# authors' own download script (github.com/yinhaoz/denoising-fluorescence). All 12 microscope /
# sample configurations, several GB. Then caches every field of view as data/fmd/<config>/<fov>.npy.
# Safe to re-run: finished parts are skipped.  bash scripts/get_fmd.sh 2>&1 | tee logs/get_fmd.log
set -euo pipefail
cd "$(dirname "$0")/.."
if [ -f data/fmd/index.json ]; then echo "data/fmd/index.json exists; nothing to do"; exit 0; fi
[ -d ref_fmd ] || git clone --depth 1 https://github.com/yinhaoz/denoising-fluorescence.git ref_fmd
SCRIPT=$(find ref_fmd -name download_dataset.sh | head -1)
[ -n "$SCRIPT" ] || { echo "download_dataset.sh not found in ref_fmd"; exit 1; }
echo "----- the authors' download script ($SCRIPT) -----"; cat "$SCRIPT"; echo "-----"

if [ -z "$(find ref_fmd -type d -name raw -print -quit)" ]; then
  # macOS ships curl but not wget; give the authors' script a minimal wget if it needs one
  if ! command -v wget >/dev/null; then
    mkdir -p .shim
    cat > .shim/wget <<'SH'
#!/usr/bin/env bash
out=""; dir="."; url=""
while [ $# -gt 0 ]; do
  case "$1" in
    -O) out="$2"; shift ;;
    -P) dir="$2"; shift ;;
    http*://*) url="$1" ;;
  esac
  shift
done
[ -n "$out" ] || { out="${url%%\?*}"; out="$dir/${out##*/}"; }
exec curl -L --fail --retry 3 -o "$out" "$url"
SH
    chmod +x .shim/wget
    export PATH="$PWD/.shim:$PATH"
  fi
  if grep -q gdown "$SCRIPT"; then source .venv/bin/activate; pip install -q gdown; fi
  (cd "$(dirname "$SCRIPT")" && bash "$(basename "$SCRIPT")")
fi

echo "----- licence / terms files shipped with the data -----"
find ref_fmd -iname "*licen*" -o -iname "*readme*" | head -5 | while read -r f; do echo "== $f"; head -20 "$f"; done
echo "-----"
source .venv/bin/activate
python scripts/prepare_fmd.py ref_fmd data/fmd
