#!/usr/bin/env bash
set -euo pipefail
D="$(cd "$(dirname "$0")" && pwd)"
cd "$D/../.."
FF="${FFMPEG:-$(command -v ffmpeg)}"
export OMNI_KIT_ACCEPT_EULA=YES OMNI_CONFIG_PATH="$PWD/.cache/kit-config" CUDA_CACHE_PATH="$PWD/.cache/cuda" OPENBLAS_NUM_THREADS=1
launch="--portable --portable-root $PWD/.cache/kit-lab --/app/extensions/registryEnabled=false --/telemetry/enableAnonymousData=false --/structuredLog/enable=false --/UJITSO/geometry=false --/persistent/UJITSO/geometry=false --/rtx/hydra/readTransformsFromFabricInRenderDelegate=false"
for d in "$PWD/runtime/corrections"/b*/; do
  [ -s "$d/acceptance.json" ] || continue
  if python3 - "$d" <<'PY'
import json,sys
from pathlib import Path
p=Path(sys.argv[1])
sys.exit(not(json.loads((p/'acceptance.json').read_text())['success'] and not json.loads((p/'left_contacts.json').read_text())['other_shape_tick_counts']))
PY
  then
    echo "accepted $d"
    [ ! -s "$d/rgb/render.json" ] || continue
    .venv-kit/bin/python -B -u "$D/render_correction_subsample.py" "$d/replay.usda" --output "$d/rgb" --width 640 --height 360 --ffmpeg "$FF" --device cuda:0 --viz none "--kit_args=$launch" > "$d/render.log" 2>&1
  fi
done
