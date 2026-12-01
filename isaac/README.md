# G1 Bottle Pick-and-Place · Isaac + SmolVLA

Unitree G1 (29 body joints) with BrainCo Revo 2 hands picks up a bottle and sets it back on the table in Isaac Lab. Newton MJWarp handles contact physics and Isaac RTX renders the current simulated scene. A fine-tuned SmolVLA checkpoint controls the final rollout in simulation.

## Demonstrated result

| Metric | Fixed-layout rollout |
|---|---:|
| Bottle rise | 4.88 cm |
| Stable off-table grasp | 0.75 s |
| Upright, table-only support after release | 4.75 s |
| External left-arm contact ticks | 0 |

[Machine-readable acceptance report](results/fixed_scene_acceptance.json). This is **one pass on training layout `g1_0107`**, not a generalization or success-rate estimate. The bottle was placed on the table, not returned to the exact starting position. No hardware rollout was performed. A [separate local rerun of the reorganized entry point](results/release_entrypoint_check.json) also passed on the same layout using the original private inputs.

## Project files

- `scenes/`: portable USD layers for the G1 workcell and public placeholder textures.
- `pipelines/dataset/`: generate physics variants and export accepted RGB/state/action trajectories to LeRobot v3.
- `pipelines/smolvla/`: RGB cache, fine-tuning, targeted corrective training, and closed-loop simulator/renderer/policy workers.
- `scripts/`, `configs/`: input decoding, asset fetch/conversion, acceptance checks, and version pins.
- `results/`: compact, simulation-only result; not raw logs, trajectories, or videos.

The policy takes one live RGB view, 29 measured body joint angles, a fixed task instruction, and three elapsed simulation time features. It predicts 16 absolute 24 Hz actions (29 joint targets plus one binary grasp target for each hand). The rollout executes eight actions per query and interpolates body targets at 240 Hz. It does not send ground-truth bottle pose to the policy. The experiment trained on 200 simulated trajectories for three epochs, then continued for 450 supervised updates with two scripted corrections branched from the policy's failed placement. The correction stage also changed the loss weights and perturbed joint observations, so this is a workflow demonstration, not an ablation.

## Run

See [Reproduction](docs/reproduction.md) for dependencies, required inputs, and the fixed-layout command. Raw recordings and their derived seed, original appearance textures, training dataset, model weights, and dependencies are **not included**. A fresh clone alone cannot reproduce the reported pass. The public textures deliberately differ from the recorded run and their effect on policy success is not assumed.

Validate the tracked files from `isaac/` with the system Python:

```bash
python3 scripts/check_release.py
```

See [Third-party assets and publication notes](docs/publication.md) before making a public repository.
