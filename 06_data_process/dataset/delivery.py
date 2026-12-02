"""Import the TEAM-03 round-table delivery (MP4 + NPZ + JSONL) into 06 episodes.

The delivery is the 2026-11-28 batch under ``scenes/episodes``:
    motion.npz, trajectory.jsonl, metrics.json,
    d435i_camera_rgb.mp4 (head), d405_rgb.mp4 (wrist)

It is not the older ``episode-1.0`` layout.  This adapter produces that layout
(with extracted PNG frames) so the validated 06.2/06.3 tooling can consume it
without changing the original delivery.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .contract import EPISODE_SCHEMA
from .io import ensure_new_directory, hash_file, write_json

CONTROL_HZ = 20.0
CAMERA_HZ = 20.0
STATE_ORDER = (
    "base_x", "base_y", "base_yaw", "lift", "arm",
    "wrist_yaw", "wrist_pitch", "wrist_roll", "gripper_raw",
)
ACTION_ORDER = ("lift", "arm", "wrist_yaw", "wrist_pitch", "wrist_roll", "gripper")
VIDEO_FILES = {
    "head": "d435i_camera_rgb.mp4",
    "wrist": "d405_rgb.mp4",
}
INSTRUCTION = "Pick up the bottle and set it down."


@dataclass
class DeliveryEpisode:
    source: Path
    motion: dict
    rows: list[dict]
    metrics: dict
    videos: dict[str, Path]
    manifest_entry: dict | None
    verification_entry: dict | None


def _read_jsonl(path: Path) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"Empty trajectory JSONL: {path}")
    return rows


def _video_info(path: Path) -> dict:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"Cannot open video: {path}")
    info = {
        "frames": int(round(capture.get(cv2.CAP_PROP_FRAME_COUNT))),
        "fps": float(capture.get(cv2.CAP_PROP_FPS)),
        "width": int(round(capture.get(cv2.CAP_PROP_FRAME_WIDTH))),
        "height": int(round(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))),
    }
    capture.release()
    return info


def _validate_arrays(motion: dict) -> int:
    required = (
        "timestamp", "observation_state", "action", "actuator_ctrl_last_substep",
        "actuator_names", "phase", "frame_index",
    )
    missing = [key for key in required if key not in motion]
    if missing:
        raise ValueError(f"motion.npz missing arrays: {missing}")
    timestamp = np.asarray(motion["timestamp"], dtype=np.float64)
    samples = len(timestamp)
    if samples < 2:
        raise ValueError("Delivery episode must contain at least two samples")
    expected = np.arange(samples) * (1.0 / CONTROL_HZ)
    if not np.allclose(timestamp, expected, atol=1e-7, rtol=0):
        raise ValueError("timestamp is not a 20 Hz sequence starting at zero")
    if np.asarray(motion["observation_state"]).shape != (samples, 9):
        raise ValueError("observation_state must be (N, 9)")
    if np.asarray(motion["action"]).shape != (samples, 6):
        raise ValueError("action must be (N, 6)")
    if np.asarray(motion["actuator_ctrl_last_substep"]).shape != (samples, 10):
        raise ValueError("actuator_ctrl_last_substep must be (N, 10)")
    if np.asarray(motion["actuator_names"]).shape != (10,):
        raise ValueError("actuator_names must contain 10 names")
    frame_index = np.asarray(motion["frame_index"])
    if frame_index.shape != (samples,) or not np.issubdtype(frame_index.dtype, np.integer):
        raise ValueError("frame_index must be an integer array of length N")
    if not np.array_equal(frame_index, np.arange(samples)):
        raise ValueError("frame_index must be 0..N-1 for the synchronized MP4s")
    for key in ("observation_state", "action", "actuator_ctrl_last_substep"):
        if not np.isfinite(np.asarray(motion[key])).all():
            raise ValueError(f"{key} contains non-finite values")
    return samples


def _validate_rows(rows: list[dict], motion: dict) -> None:
    samples = len(rows)
    state = np.asarray(motion["observation_state"], dtype=np.float64)
    action = np.asarray(motion["action"], dtype=np.float64)
    ctrl = np.asarray(motion["actuator_ctrl_last_substep"], dtype=np.float64)
    for index, row in enumerate(rows):
        checks = (
            ("observation_q", state[index, :5]),
            ("observation_base", state[index, 6:9]),
            ("observation_gripper", state[index, 5]),
            ("target_q", action[index, :5]),
            ("gripper_command", action[index, 5]),
            ("action_ctrl_last_substep", ctrl[index]),
        )
        for key, expected in checks:
            if key not in row:
                raise ValueError(f"trajectory row {index} missing {key}")
            if not np.allclose(np.asarray(row[key], dtype=np.float64),
                               np.asarray(expected, dtype=np.float64), atol=1e-5, rtol=0):
                raise ValueError(f"trajectory row {index} {key} does not match motion.npz")


def load_delivery(source, *, verify_videos: bool = True,
                  manifest_entry: dict | None = None,
                  verification_entry: dict | None = None) -> DeliveryEpisode:
    source = Path(source)
    motion_path = source / "motion.npz"
    trajectory_path = source / "trajectory.jsonl"
    metrics_path = source / "metrics.json"
    for path in (motion_path, trajectory_path, metrics_path):
        if not path.exists():
            raise FileNotFoundError(f"Missing delivery file: {path}")
    with np.load(motion_path, allow_pickle=False) as archive:
        motion = {key: archive[key].copy() for key in archive.files}
    samples = _validate_arrays(motion)
    rows = _read_jsonl(trajectory_path)
    if len(rows) != samples:
        raise ValueError(f"trajectory.jsonl has {len(rows)} rows, motion.npz has {samples}")
    _validate_rows(rows, motion)
    metrics = json.loads(metrics_path.read_text())
    if not isinstance(metrics.get("passed"), bool):
        raise ValueError("metrics.json must contain a boolean passed field")
    if manifest_entry is not None and "frames" in manifest_entry:
        if int(manifest_entry["frames"]) != samples:
            raise ValueError("manifest frames do not match motion.npz")
    if verification_entry is not None and "frames_per_camera" in verification_entry:
        if int(verification_entry["frames_per_camera"]) != samples:
            raise ValueError("delivery_verification frames do not match motion.npz")
    videos = {}
    for camera, filename in VIDEO_FILES.items():
        path = source / filename
        if not path.exists():
            raise FileNotFoundError(f"Missing video: {path}")
        if verify_videos:
            info = _video_info(path)
            if info["frames"] != samples:
                raise ValueError(f"{filename}: {info['frames']} frames != {samples} samples")
            if abs(info["fps"] - CAMERA_HZ) > 1e-6:
                raise ValueError(f"{filename}: fps {info['fps']} != {CAMERA_HZ}")
            if (info["width"], info["height"]) != (320, 240):
                raise ValueError(f"{filename}: expected 320x240, got {info['width']}x{info['height']}")
        videos[camera] = path
    return DeliveryEpisode(
        source=source, motion=motion, rows=rows, metrics=metrics,
        videos=videos, manifest_entry=manifest_entry,
        verification_entry=verification_entry,
    )


def _extract_frames(delivery: DeliveryEpisode, output: Path) -> None:
    images = output / "images"
    images.mkdir()
    expected = len(delivery.motion["timestamp"])
    for camera, path in delivery.videos.items():
        capture = cv2.VideoCapture(str(path))
        if not capture.isOpened():
            raise ValueError(f"Cannot open video: {path}")
        count = 0
        try:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                if count >= expected:
                    raise ValueError(f"{path} has more frames than motion.npz")
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                Image.fromarray(rgb).save(images / f"{count:06d}_{camera}.png")
                count += 1
        finally:
            capture.release()
        if count != expected:
            raise ValueError(f"{path} has {count} frames, expected {expected}")


def convert_delivery_episode(delivery: DeliveryEpisode, output, *,
                             scene_sha256: str, extract_frames: bool = True) -> dict:
    output = ensure_new_directory(output)
    motion = delivery.motion
    samples = len(motion["timestamp"])
    raw_state = np.asarray(motion["observation_state"], dtype=np.float64)
    # Delivery order: lift, arm, wrist yaw/pitch/roll, gripper, base x/y/yaw.
    state = np.column_stack([
        raw_state[:, 6], raw_state[:, 7], raw_state[:, 8],
        raw_state[:, 0], raw_state[:, 1], raw_state[:, 2],
        raw_state[:, 3], raw_state[:, 4], raw_state[:, 5],
    ])
    next_state = np.vstack([state[1:], state[-1:]]) if samples > 1 else state.copy()
    timestamp = np.asarray(motion["timestamp"], dtype=np.float64)
    time = timestamp.copy()
    next_time = timestamp + (1.0 / CONTROL_HZ)
    actions = np.asarray(motion["action"], dtype=np.float64)
    actuator_ctrl = np.asarray(motion["actuator_ctrl_last_substep"], dtype=np.float64)
    actuator_names = [str(name) for name in motion["actuator_names"]]
    images = samples if extract_frames else 0
    image_index = np.asarray(motion["frame_index"], dtype=np.int64) if extract_frames \
        else np.full(samples, -1, dtype=np.int64)
    image_time = timestamp.copy() if extract_frames else np.array([], dtype=np.float64)

    metrics = delivery.metrics
    manifest = delivery.manifest_entry or {}
    verification = delivery.verification_entry or {}
    result = {
        "success": bool(metrics.get("passed")),
        "peak_lift_m": metrics.get("peak_lift_m"),
        "place_xy_shift_m": metrics.get("place_xy_shift_m"),
        "final_tilt_deg": metrics.get("final_tilt_deg"),
        "sampled_robot_table_contact_count": metrics.get("sampled_robot_table_contact_count"),
    }
    metadata = {
        "schema_version": EPISODE_SCHEMA,
        "episode_id": delivery.source.name,
        "embodiment": "stretch3",
        "instruction": INSTRUCTION,
        "controller": "g1_tcp_round_table_delivery",
        "vla_loaded": False,
        "samples": samples,
        "state_order": list(STATE_ORDER),
        "state_units": "metres/radians; gripper_raw uses official [-0.376,0.56] calibration",
        "actuator_order": actuator_names,
        "action_order": list(ACTION_ORDER),
        "action_semantics": "semantic action contract",
        "images": images,
        "control_hz": CONTROL_HZ,
        "camera_hz": CAMERA_HZ,
        "image_alignment": "MP4 frame i is the pre-action observation for sample i",
        "privileged_fields": ["bottle_world_position_trajectory_jsonl"],
        "scene_sha256": scene_sha256,
        "seed": int(manifest.get("proposal", delivery.source.name.split("_")[-1])),
        "result": result,
        "delivery": {
            "manifest": manifest,
            "verification": verification,
            "metrics": metrics,
            "videos": {camera: str(path.relative_to(delivery.source)) for camera, path in delivery.videos.items()},
            "source_time_offset_s": (
                float(delivery.rows[0]["observation_t"]) - float(timestamp[0])
                if "observation_t" in delivery.rows[0] else None
            ),
            "trajectory_sha256": manifest.get("trajectory_sha256"),
        },
    }
    (output / "episode.json").write_text(json.dumps(metadata, indent=2) + "\n")
    np.savez_compressed(
        output / "trajectory.npz",
        time=time,
        next_time=next_time,
        state=state,
        next_state=next_state,
        actuator_ctrl=actuator_ctrl,
        actions=actions,
        image_index=image_index,
        image_time=image_time,
    )
    if extract_frames:
        _extract_frames(delivery, output)
    return {
        "episode_id": metadata["episode_id"],
        "samples": samples,
        "images": images,
        "success": result["success"],
        "source": str(delivery.source.resolve()),
        "output": str(output.resolve()),
    }


def _manifest_index(path: Path | None) -> dict:
    if path is None or not path.exists():
        return {}
    payload = json.loads(path.read_text())
    if isinstance(payload, dict) and "episodes" in payload:
        payload = payload["episodes"]
    return {int(entry["episode"]): entry for entry in payload if "episode" in entry}


def _verification_index(path: Path | None) -> dict:
    if path is None or not path.exists():
        return {}
    payload = json.loads(path.read_text())
    return {entry["episode"]: entry for entry in payload.get("episodes", [])}


def import_delivery_root(input_root, output_root, *, scene, extract_frames: bool = True,
                         limit: int | None = None, manifest_path=None,
                         verification_path=None) -> dict:
    input_root = Path(input_root)
    output_root = Path(output_root)
    scene = Path(scene)
    if not scene.exists():
        raise FileNotFoundError(f"Scene not found for scene_sha256: {scene}")
    scene_sha256 = hash_file(scene)
    manifest = _manifest_index(Path(manifest_path) if manifest_path else None)
    verification = _verification_index(Path(verification_path) if verification_path else None)
    episodes = sorted(path for path in input_root.iterdir()
                      if path.is_dir() and (path / "motion.npz").exists())
    if limit is not None:
        episodes = episodes[:limit]
    if not episodes:
        raise FileNotFoundError(f"No delivery episodes under {input_root}")
    output_root = ensure_new_directory(output_root)
    records = []
    failures = 0
    for source in episodes:
        number = int(source.name.split("_")[-1])
        try:
            delivery = load_delivery(
                source, verify_videos=extract_frames,
                manifest_entry=manifest.get(number),
                verification_entry=verification.get(source.name),
            )
            summary = convert_delivery_episode(
                delivery, output_root / source.name,
                scene_sha256=scene_sha256, extract_frames=extract_frames,
            )
            records.append({**summary, "valid": True})
            print(f"[OK] {source.name}: {summary['samples']} samples, {summary['images']} images")
        except Exception as exc:
            failures += 1
            records.append({"source": str(source.resolve()), "valid": False,
                            "error": f"{type(exc).__name__}: {exc}"})
            print(f"[FAILED] {source.name}: {exc}")
    write_json(output_root / "import_report.json", {
        "schema_version": "delivery-import-1.0",
        "input": str(input_root.resolve()),
        "scene": str(scene.resolve()),
        "scene_sha256": scene_sha256,
        "episodes": len(records),
        "imported": sum(record["valid"] for record in records),
        "failed": failures,
        "extract_frames": extract_frames,
        "records": records,
    })
    return {
        "output": str(output_root),
        "episodes": len(records),
        "imported": sum(record["valid"] for record in records),
        "failed": failures,
    }
