# Reproduction

Run the commands from `isaac/` in the combined repository.

## Existing local experiment

On a machine that already has the original experiment:

```bash
bash scripts/use_existing_run.sh /path/to/g1_revo2_real2sim
G1_SCENE="$PWD/runtime/seed/exact_scene.usda" \
  bash pipelines/smolvla/run_closed.sh fresh_fix \
  "$PWD/runtime/checkpoints/correction450.pt" 8 17 ramp .01344 .01868
```

The helper creates ignored symlinks, not a copy of the dataset or model. Use a new run name each time. The wrapper starts Newton physics, Isaac RTX and the policy as separate processes, and stores the acceptance result, camera-query frames and logs under `runtime/runs/fresh_fix/`. The default scene in a fresh clone is the public-appearance version. The `G1_SCENE` override selects the exact private appearance for the original experimental result. Take care not to stage the original workspace in place of this repository.

## Fresh environment and inputs

- Verified stack: Linux x86-64, Python 3.12.15, Isaac Lab v3.0.0 commit and upstream lock SHA-256 in `configs/runtime.lock.json`, Isaac Sim 6.2.0, Newton 1.6.1 (MJWarp), and RTX 4090 Laptop GPU (16 GiB). Use separate `.venv-lab` and `.venv-kit` environments. Below, stop if either lock check fails and replace the interpreter path with the local 3.12.15 interpreter. Use the frozen UV lock with `--extra importers` for the first and `--extra isaacsim` for the second. The wrappers set the Kit EULA-acceptance environment switch; run only after reviewing and accepting the applicable NVIDIA license.
  ```bash
  mkdir -p .cache
  git clone --depth 1 --branch v3.0.0 https://github.com/isaac-sim/IsaacLab.git .cache/IsaacLab
  test "$(git -C .cache/IsaacLab rev-parse HEAD)" = e3f7d9ff1f5d7f8280de3ece9000b7117f66bcf4
  echo "2d39902630e1424ce00093d0576a2689b3606572f8b9a531330a8d8abeb1eb60  .cache/IsaacLab/uv.lock" | sha256sum --check
  UV_PROJECT_ENVIRONMENT="$PWD/.venv-lab" uv sync --project .cache/IsaacLab --frozen --extra importers --python /path/to/python3.12
  UV_PROJECT_ENVIRONMENT="$PWD/.venv-kit" uv sync --project .cache/IsaacLab --frozen --extra isaacsim --python /path/to/python3.12
  ```
- Install policy packages into `runtime/deps` (separate from the Isaac packages): `uv pip install --python .venv-kit/bin/python --target runtime/deps --no-deps -r configs/policy-deps.lock.txt`. This overlays the tested extras on the locked Kit environment rather than replacing its Torch. FFmpeg is needed for rendered dataset clips.
- Fetch and audit the pinned vendor source, then build the local USD:
  ```bash
  python3 scripts/fetch_assets.py
  python3 scripts/audit_assets.py
  python3 scripts/prepare_unitree_tip_candidate.py .cache/g1-revo2-source
  .venv-lab/bin/python scripts/build_candidate_usd.py \
    .cache/g1-revo2-source/g1_29dof_mode_15_brainco_hand.urdf \
    .cache/robot-candidates/g1-revo2-v2 --robot-type Humanoid
  ```
- Store the authorized 1103 seed at `runtime/seed/1103.npz` (see `"$PY" scripts/prepare_bottle_episode.py --help` after sourcing the policy environment for the decoder); an arbitrary episode will not reproduce the result. Keep any exact scene and its private texture dependencies outside Git and pass the absolute USD path via `G1_SCENE`.
- Set `G1_RENDER_ANCHOR` to an absolute compatible camera replay USD (or symlink it at `runtime/seed/render_anchor.usda`). The renderer needs its `/World/ReferenceFront` and Newton transform slots. Use a replay from the dataset variant script with the same asset and camera; the local helper links the original exact anchor. Changing the appearance requires changing the anchor as well.
- Put the authorized LeRobot v3 dataset in `runtime/datasets/g1_grasp_bottle_200/`, or set `G1_DATASET`. The training reader expects the exact 200-episode, 86,600-frame, 24 Hz single-camera schema, not arbitrary LeRobot datasets.
- In `runtime/hf` (or `HF_HOME`), populate pinned Hugging Face snapshots for `lerobot/smolvla_base` at `5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6` and `HuggingFaceTB/SmolVLM2-500M-Video-Instruct` at `4cde9d208e19519c36917aa170fffc7e381aa0ad`. The launch environment uses offline mode. The corrected policy checkpoint contains the tuned weights and normalization, not the original frozen model.

## Data and training entry points

1. `pipelines/dataset/run_variant.py` accepts a decoded seed and object offset, executes a variant, and exports a Newton replay. Use `scripts/assess_bottle_placement.py` on its `trajectory.jsonl` and require zero external left-arm contacts. Render the accepted replay at 24 Hz with `scenes/bottle/left_hand_clear_fixed/render_reference_front.py`; `pipelines/dataset/export_multi.py` builds and verifies LeRobot episodes. The original batch scheduler is not shipped; this pipeline exposes the component stages.
2. `source pipelines/smolvla/env.sh`, then run `"$PY" -B pipelines/smolvla/train.py --prepare` to build the 11,000-anchor frame cache. Use a new tree or remove the generated cache when replacing the dataset. Run `"$PY" -B pipelines/smolvla/train_full.py --clock` to train three epochs. This is separate from the 160/40 offline pilot.
3. The standard `run_closed.sh` can save a failed model's action chunks. `run_corrected.sh --recorded /path/to/bridge --interpolate` branches from that action prefix and generates a scripted corrective candidate. The published continuation used two accepted frame-282 branches, with 12 frames to opening and 16 frames held open. Include `--output runtime/corrections/bNAME --bottle-xy .01344 .01868` and use the same scene override as the failing policy run. Put accepted corrections in `runtime/corrections/b*/` and run `render_corrections.sh` (set `FFMPEG` if needed), then `"$PY" -B pipelines/smolvla/train_correction.py`. This generates `runtime/runs/correction450/checkpoint.pt`.
4. For a clean reset with supplied weights, use the command above, pointing its checkpoint argument to your trusted `.pt`. A lightweight setup without full RGB extraction can instead supply the matching `runtime/frame_cache/manifest.json` with exact ordered `state_names` and `action_names`.

Do not use generated commands on physical hardware. This experiment uses a fixed pelvis, one tabletop scene, and a task-specific controller mapping.
