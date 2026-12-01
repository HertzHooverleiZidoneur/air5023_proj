#!/usr/bin/env bash
# Reuse an existing trusted local experiment without copying raw data or weights into Git.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
src="$(realpath -e "${1:?usage: bash scripts/use_existing_run.sh /path/to/original/project}")"
s="$src/out/g1_smolvla_pilot"
r="$root/runtime"
link() {
  local source="$1" dest="$2"
  [[ -e "$source" ]] || { printf 'Missing: %s\n' "$source" >&2; return 1; }
  if [[ -L "$dest" ]] && [[ "$(readlink "$dest")" = "$source" ]]; then return; fi
  [[ ! -e "$dest" && ! -L "$dest" ]] || { printf 'Refusing to replace: %s\n' "$dest" >&2; return 1; }
  mkdir -p "$(dirname "$dest")"
  ln -s "$source" "$dest"
}
link "$src/.venv-lab" "$root/.venv-lab"
link "$src/.venv-kit" "$root/.venv-kit"
for x in assets robot-candidates kit-config; do link "$src/.cache/$x" "$root/.cache/$x"; done
for x in hf deps frame_cache corrections; do link "$s/$x" "$r/$x"; done
link "$src/out/g1_bottle_1103_real_replay/1103.npz" "$r/seed/1103.npz"
link "$src/out/g1_bottle_1103_real_replay/left_hand_clear_fixed/scene.usda" "$r/seed/exact_scene.usda"
link "$src/out/g1_bottle_isaac_mimic_pilot/batch200/g1_grasp_bottle_200" "$r/datasets/g1_grasp_bottle_200"
link "$src/out/g1_bottle_isaac_mimic_pilot/anchor/replay.usda" "$r/seed/render_anchor.usda"
link "$s/correction450/checkpoint.pt" "$r/checkpoints/correction450.pt"
printf 'Local inputs linked. Set G1_SCENE="$PWD/runtime/seed/exact_scene.usda" for the recorded appearance.\n'
