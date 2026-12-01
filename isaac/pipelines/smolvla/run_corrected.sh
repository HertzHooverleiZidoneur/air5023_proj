#!/usr/bin/env bash
set -euo pipefail
D="$(cd "$(dirname "$0")" && pwd)"
cd "$D/../.."
S="$PWD/scenes/bottle"
export OPENBLAS_NUM_THREADS=1
exec .venv-lab/bin/python -B -u "$D/corrected_physics.py" --input "${G1_SEED:-$PWD/runtime/seed/1103.npz}" --scene "${G1_SCENE:-$S/left_hand_clear_fixed/scene.usda}" --start 8 --end 26 --pelvis .463 -.07 .8 --device cuda:0 --viz none --left-clear-xyz -.07 .035 .045 --approach-lift-m .017 --release-at 21.22 --retreat-xyz -.07 -.035 .015 --place-arm-hold 18 "$@"
