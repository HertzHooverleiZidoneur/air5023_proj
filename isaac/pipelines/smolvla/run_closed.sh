#!/usr/bin/env bash
set -euo pipefail
D="$(cd "$(dirname "$0")" && pwd)"
cd "$D/../.."
[[ $# -ge 2 ]] || { echo "Usage: run_closed.sh RUN_NAME /absolute/checkpoint.pt [CONSUME] [SEED] [ramp] [DX DY]" >&2; exit 2; }
[[ "$1" =~ ^[a-zA-Z0-9][a-zA-Z0-9_.-]*$ ]] || { echo "Invalid run name" >&2; exit 2; }
anchor="${G1_RENDER_ANCHOR:-$PWD/runtime/seed/render_anchor.usda}"
export G1_RENDER_ANCHOR="$(realpath -e "$anchor")"
dest="$PWD/runtime/runs/$1"; ckpt="$(realpath -e "$2")"; consume="${3:-8}"; seed="${4:-17}"
extra=()
if [ "${5:-}" = ramp ]; then extra+=(--interpolate); fi
if [ "$#" -ge 7 ]; then extra+=(--bottle-xy "$6" "$7"); fi
mkdir -p "$PWD/runtime/runs"; mkdir "$dest"; mkdir "$dest/bridge"
b="$dest/bridge"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
launch="--portable --portable-root $PWD/.cache/kit-lab --/app/extensions/registryEnabled=false --/telemetry/enableAnonymousData=false --/structuredLog/enable=false --/UJITSO/geometry=false --/persistent/UJITSO/geometry=false --/rtx/hydra/readTransformsFromFabricInRenderDelegate=false"
OMNI_KIT_ACCEPT_EULA=YES OMNI_CONFIG_PATH="$PWD/.cache/kit-config" CUDA_CACHE_PATH="$PWD/.cache/cuda" .venv-kit/bin/python -B -u "$D/render_live.py" --bridge "$b" --device cuda:0 --viz none "--kit_args=$launch" > "$dest/render.log" 2>&1 &
rp=$!
(source "$D/env.sh"; exec "$PY" -B -u "$D/policy_worker.py" --bridge "$b" --checkpoint "$ckpt" --seed "$seed") >"$dest/policy.log" 2>&1 &
pp=$!
bash "$D/run_physics.sh" --output "$dest/sim" --bridge "$b" --consume "$consume" "${extra[@]}" >"$dest/physics.log" 2>&1 &
sp=$!
cleanup(){ touch "$b/done"; for pid in "$rp" "$pp" "$sp"; do kill "$pid" 2>/dev/null || :; done; wait || :; }
trap cleanup EXIT
finished="";
wait -n -p finished "$sp" "$pp" "$rp" || { echo "worker failed: ${finished:-unknown}" >&2; exit 1; }
[ "$finished" = "$sp" ] || { echo "worker ended prematurely: $finished" >&2; exit 1; }
touch "$b/done"
python3 scripts/assess_bottle_placement.py "$dest/sim/trajectory.jsonl" >"$dest/acceptance.json"
cat "$dest/acceptance.json"
