import json
from pathlib import Path

import numpy as np

from dataset.contract import load_model_contract
from dataset.delivery import convert_delivery_episode, load_delivery
from dataset.export import export_from_root
from dataset.processor import process_episode
from dataset.split import split_processed

CONTRACT = Path(__file__).resolve().parents[1] / "configs" / "round_table_contract.yaml"


def make_delivery(root, samples=4):
    root.mkdir()
    timestamps = np.arange(samples) / 20.0
    observation_state = np.zeros((samples, 9), dtype=np.float32)
    observation_state[:, 0] = np.linspace(0.55, 0.60, samples)  # lift
    observation_state[:, 1] = np.linspace(0.0, 0.02, samples)   # arm
    observation_state[:, 5] = 0.50                             # gripper raw
    observation_state[:, 6] = 3.525                            # base x
    observation_state[:, 7] = -1.300                           # base y
    observation_state[:, 8] = -0.002                           # base yaw
    action = np.zeros((samples, 6), dtype=np.float32)
    action[:, 0] = np.linspace(0.55, 0.60, samples)
    action[:, 1] = np.linspace(0.0, 0.02, samples)
    action[:, 5] = 1.0
    actuator = np.zeros((samples, 10), dtype=np.float32)
    names = np.array([
        "left_wheel_vel", "right_wheel_vel", "lift", "arm", "wrist_yaw",
        "wrist_pitch", "wrist_roll", "gripper", "head_pan", "head_tilt",
    ])
    with open(root / "motion.npz", "wb") as stream:
        np.savez_compressed(
            stream, timestamp=timestamps, observation_state=observation_state,
            action=action, actuator_ctrl_last_substep=actuator,
            actuator_names=names, phase=np.array(["reach"] * samples),
            frame_index=np.arange(samples, dtype=np.int64),
        )
    rows = []
    for index in range(samples):
        rows.append({
            "observation_q": observation_state[index, :5].tolist(),
            "observation_base": observation_state[index, 6:9].tolist(),
            "observation_gripper": float(observation_state[index, 5]),
            "target_q": action[index, :5].tolist(),
            "gripper_command": float(action[index, 5]),
            "action_ctrl_last_substep": actuator[index].tolist(),
            "observation_t": float(timestamps[index] + 1.0),
            "t": float(timestamps[index] + 1.05),
            "phase": "reach",
            "pos": [3.55, -2.08, 0.76],
        })
    (root / "trajectory.jsonl").write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    (root / "metrics.json").write_text(json.dumps({
        "passed": True, "peak_lift_m": 0.08, "place_xy_shift_m": 0.04,
        "final_tilt_deg": 0.001, "sampled_robot_table_contact_count": 0,
    }))
    for filename in ("d435i_camera_rgb.mp4", "d405_rgb.mp4"):
        (root / filename).write_bytes(b"")
    return root


def test_delivery_import_exports_semantic_round_table_data(tmp_path):
    source = make_delivery(tmp_path / "episode_000")
    delivery = load_delivery(
        source, verify_videos=False,
        manifest_entry={"episode": 0, "proposal": 7, "frames": 4},
        verification_entry={"episode": "episode_000", "frames_per_camera": 4},
    )
    raw = tmp_path / "raw/episode_000"
    summary = convert_delivery_episode(delivery, raw, scene_sha256="a" * 64,
                                       extract_frames=False)
    assert summary["samples"] == 4
    metadata = json.loads((raw / "episode.json").read_text())
    assert metadata["state_order"][0] == "base_x"
    assert metadata["action_order"] == ["lift", "arm", "wrist_yaw", "wrist_pitch", "wrist_roll", "gripper"]
    assert metadata["images"] == 0
    with np.load(raw / "trajectory.npz", allow_pickle=False) as archive:
        assert archive["state"].shape == (4, 9)
        assert archive["actions"].shape == (4, 6)
        assert archive["image_index"].tolist() == [-1, -1, -1, -1]

    processed_root = tmp_path / "processed"
    processed_root.mkdir()
    process_episode(raw, processed_root / "episode_000", copy_images=False)
    split = split_processed(processed_root, seed=7)
    contract = load_model_contract(CONTRACT)
    dataset = export_from_root(processed_root, tmp_path / "dataset", contract, split)
    assert dataset["contract"]["name"] == "g1_round_table_delivery_v1"
    with np.load(tmp_path / "dataset/episodes/episode_000.npz", allow_pickle=False) as archive:
        assert archive["state"].shape == (4, 9)
        assert archive["actions"].shape == (4, 6)
