"""TEAM-06: validate, clean and export non-privileged episode arrays."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import shutil

import numpy as np

from .contract import PRIVILEGED_FIELDS, PROCESSED_SCHEMA
from .io import ensure_new_directory, hash_file, load_episode, write_json
from .validator import assert_valid, validate_episode

PROCESSOR_VERSION = "1.0.0"
KEEP_ARRAYS = ("time", "next_time", "state", "next_state", "actuator_ctrl",
               "image_index", "image_time")


def process_episode(source, output, *, verify_images: bool = True,
                    copy_images: bool = False, hash_images: bool = False) -> dict:
    source = Path(source)
    output = Path(output)
    validation = validate_episode(
        source, verify_images=verify_images, hash_images=hash_images, strict=False
    )
    assert_valid(validation)
    metadata, data = load_episode(source)
    n = int(metadata["samples"])
    ensure_new_directory(output)

    arrays = {key: data[key] for key in KEEP_ARRAYS}
    if "actions" in data:
        arrays["actions"] = data["actions"]
    np.savez_compressed(output / "transitions.npz", **arrays)

    if copy_images and metadata["images"]:
        (output / "images").mkdir()
        for index in range(metadata["images"]):
            for camera in ("head", "wrist"):
                name = f"{index:06d}_{camera}.png"
                shutil.copy2(source / "images" / name, output / "images" / name)
        image_root = (output / "images").resolve()
    else:
        image_root = (source / "images").resolve()

    excluded = [name for name in PRIVILEGED_FIELDS if name in data]
    report = {
        "schema_version": PROCESSED_SCHEMA,
        "processor_version": PROCESSOR_VERSION,
        "episode_id": metadata.get("episode_id", source.name),
        "source": str(source.resolve()),
        "samples": n,
        "duration_seconds": float(data["next_time"][-1] - data["time"][0]),
        "state_order": metadata["state_order"],
        "state_mean": data["state"].mean(axis=0).tolist(),
        "state_std": data["state"].std(axis=0).tolist(),
        "images": metadata["images"],
        "image_root": str(image_root),
        "action_semantics": metadata["action_semantics"],
        "actuator_order": metadata["actuator_order"],
        "state_units": metadata["state_units"],
        "instruction": metadata["instruction"],
        "controller": metadata["controller"],
        "seed": metadata["seed"],
        "scene_sha256": metadata["scene_sha256"],
        "control_hz": metadata["control_hz"],
        "camera_hz": metadata["camera_hz"],
        "result": metadata["result"],
        "excluded_privileged_fields": excluded,
        "vla_training_dataset": False,
        "quality": dict(validation.metrics),
        "warnings": list(validation.warnings),
        "provenance": {
            "episode_schema": metadata["schema_version"],
            "processed_schema": PROCESSED_SCHEMA,
            "processor_version": PROCESSOR_VERSION,
            "file_hashes": dict(validation.metrics.get("file_hashes", {})),
        },
    }
    if "actions" in data:
        report["actions_shape"] = list(data["actions"].shape)
        report["action_order"] = metadata.get("action_order")
    write_json(output / "report.json", report)
    write_json(output / "manifest.json", {
        "schema_version": "processed-manifest-1.0",
        "processor_version": PROCESSOR_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source": str(source.resolve()),
        "output": str(output.resolve()),
        "episode_id": metadata.get("episode_id", source.name),
        "episode_schema": metadata["schema_version"],
        "processed_schema": PROCESSED_SCHEMA,
        "samples": n,
        "images": metadata["images"],
        "excluded_privileged_fields": excluded,
        "vla_training_dataset": False,
        "file_hashes": {
            "episode.json": validation.metrics["file_hashes"]["episode.json"],
            "trajectory.npz": validation.metrics["file_hashes"]["trajectory.npz"],
        },
    })
    return report
