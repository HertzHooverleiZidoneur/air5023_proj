"""Test fixtures for TEAM-06 (no TEAM-03 data required)."""
from __future__ import annotations

import base64
import json
from pathlib import Path

import numpy as np

PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk"
    "YAAAAAYAAjCB0C8AAAAASUVORK5CYII="
)

STATE_ORDER = (
    "base_x", "base_y", "base_yaw", "lift", "arm", "wrist_yaw",
    "wrist_pitch", "wrist_roll", "head_pan", "head_tilt", "gripper_raw",
)
ACTION_ORDER = (
    "base_v", "base_w", "lift", "arm", "wrist_yaw", "wrist_pitch",
    "wrist_roll", "head_pan", "head_tilt", "gripper",
)


def make_raw_episode(root, *, samples: int = 4, images: int = 2,
                     include_actions: bool = False, include_privileged: bool = True,
                     success: bool = False, state_order=STATE_ORDER) -> Path:
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    state_dim = len(state_order)
    state = np.zeros((samples, state_dim), dtype=np.float64)
    for index in range(samples):
        state[index, 0] = 0.1 * index
        if state_dim > 1:
            state[index, 1] = 0.0
    next_state = np.vstack([state[1:], state[-1:]]) if samples else state
    if samples:
        next_state[-1, 0] += 0.1
    metadata = {
        "schema_version": "episode-1.0",
        "samples": samples,
        "state_order": list(state_order),
        "actuator_order": ["base_left", "base_right", "lift", "arm"],
        "images": images,
        "control_hz": 20,
        "camera_hz": 10,
        "action_semantics": "low-level actuator control" if not include_actions else "semantic action contract",
        "state_units": "metres/radians",
        "instruction": "synthetic 06 fixture",
        "controller": "synthetic_fixture",
        "seed": 7,
        "scene_sha256": "a" * 64,
        "result": {"success": success},
    }
    data = {
        "time": np.arange(samples) * 0.05,
        "next_time": (np.arange(samples) + 1) * 0.05,
        "state": state,
        "next_state": next_state,
        "actuator_ctrl": np.ones((samples, 4)),
        "image_index": np.full(samples, -1, dtype=np.int64),
        "image_time": np.array([], dtype=np.float64),
    }
    if images:
        image_times = np.linspace(data["next_time"][0], data["next_time"][-1], images)
        indices = []
        for tick in data["next_time"]:
            eligible = np.where(image_times <= tick + 1e-9)[0]
            indices.append(int(eligible[-1]) if len(eligible) else 0)
        data["image_index"] = np.asarray(indices, dtype=np.int64)
        data["image_time"] = image_times
    if include_privileged:
        data["qpos"] = np.zeros((samples, 9))
        data["qvel"] = np.zeros((samples, 8))
        metadata["privileged_fields"] = ["qpos", "qvel"]
    if include_actions:
        actions = np.zeros((samples, len(ACTION_ORDER)), dtype=np.float64)
        actions[:, 0] = 0.1
        actions[:, 1] = 0.0
        actions[:, 2] = 0.2
        actions[:, 3] = 0.1
        actions[:, -1] = 1.0
        data["actions"] = actions
        metadata["action_order"] = list(ACTION_ORDER)
    (root / "episode.json").write_text(json.dumps(metadata, indent=2) + "\n")
    np.savez_compressed(root / "trajectory.npz", **data)
    if images:
        image_dir = root / "images"
        image_dir.mkdir()
        for index in range(images):
            for camera in ("head", "wrist"):
                (image_dir / f"{index:06d}_{camera}.png").write_bytes(PNG)
    return root
