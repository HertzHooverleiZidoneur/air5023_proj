"""TEAM-06 episode validation and quality checks.

This validator is intentionally strict: malformed episodes fail with explicit
errors instead of being silently skipped.  It also reports non-fatal warnings
(for example extra image files or a missing privileged-field declaration).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .contract import (
    EPISODE_SCHEMA, PRIVILEGED_FIELDS, REQUIRED_ARRAYS, REQUIRED_METADATA_KEYS,
    EpisodeValidationError,
)
from .io import hash_file, read_json
from .timing import alignment_report


@dataclass
class ValidationReport:
    source: str
    valid: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    metrics: dict = field(default_factory=dict)
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "source": self.source,
            "valid": self.valid,
            "errors": list(self.errors),
            "warnings": list(self.warnings),
            "metrics": dict(self.metrics),
            "metadata": dict(self.metadata),
        }


def _is_int(value) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def _is_number(value) -> bool:
    return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool)


def validate_episode(source, *, verify_images: bool = True, hash_images: bool = False,
                     strict: bool = False) -> ValidationReport:
    source = Path(source)
    report = ValidationReport(source=str(source), valid=True)
    errors = report.errors
    warnings = report.warnings

    def error(message: str) -> None:
        errors.append(message)

    def warn(message: str) -> None:
        warnings.append(message)

    if not source.is_dir():
        error(f"episode directory not found: {source}")
        report.valid = False
        return report

    metadata_path = source / "episode.json"
    trajectory_path = source / "trajectory.npz"
    try:
        metadata = read_json(metadata_path)
    except Exception as exc:
        error(f"cannot read episode.json: {exc}")
        report.valid = False
        return report
    report.metadata = metadata

    if metadata.get("schema_version") != EPISODE_SCHEMA:
        error(f"unsupported schema_version: {metadata.get('schema_version')!r}")
    for key in REQUIRED_METADATA_KEYS:
        if key not in metadata:
            error(f"missing metadata key: {key}")

    samples = metadata.get("samples")
    if not _is_int(samples) or samples < 1:
        error("samples must be a positive integer")
        samples = None

    state_order = metadata.get("state_order")
    if not isinstance(state_order, (list, tuple)) or not state_order:
        error("state_order must be a non-empty list")
        state_order = []
    elif len(set(state_order)) != len(state_order):
        error("state_order contains duplicate names")

    actuator_order = metadata.get("actuator_order")
    if not isinstance(actuator_order, (list, tuple)) or not actuator_order:
        error("actuator_order must be a non-empty list")
        actuator_order = []
    elif len(set(actuator_order)) != len(actuator_order):
        error("actuator_order contains duplicate names")

    images = metadata.get("images")
    if not _is_int(images) or images < 0:
        error("images must be a non-negative integer")
        images = 0

    control_hz = metadata.get("control_hz")
    camera_hz = metadata.get("camera_hz")
    if not _is_number(control_hz) or control_hz <= 0:
        error("control_hz must be positive")
        control_hz = None
    if not _is_number(camera_hz) or camera_hz <= 0:
        error("camera_hz must be positive")
        camera_hz = None
    if _is_number(control_hz) and _is_number(camera_hz) and camera_hz > control_hz:
        warn("camera_hz is greater than control_hz")

    for key in ("action_semantics", "state_units", "instruction", "controller"):
        if not isinstance(metadata.get(key), str):
            error(f"{key} must be a string")
    if not isinstance(metadata.get("seed"), int) or isinstance(metadata.get("seed"), bool):
        error("seed must be an integer")
    scene_hash = metadata.get("scene_sha256")
    if not isinstance(scene_hash, str) or not scene_hash:
        error("scene_sha256 must be a non-empty string")
    elif len(scene_hash) != 64:
        warn("scene_sha256 is not a 64-character SHA-256 hex string")

    result = metadata.get("result")
    if not isinstance(result, dict):
        error("result must be an object")
    elif not isinstance(result.get("success"), bool):
        error("result.success must be a boolean")

    if not trajectory_path.exists():
        error(f"trajectory.npz not found: {trajectory_path}")
        report.valid = False
        return report
    try:
        with np.load(trajectory_path, allow_pickle=False) as archive:
            data = {name: archive[name].copy() for name in archive.files}
    except Exception as exc:
        error(f"cannot read trajectory.npz: {exc}")
        report.valid = False
        return report

    for key in REQUIRED_ARRAYS:
        if key not in data:
            error(f"missing trajectory array: {key}")
    if errors:
        report.valid = False
        report.metrics = _base_metrics(data, samples, images)
        return report

    n = samples
    state_dim = len(state_order)
    actuator_dim = len(actuator_order)

    if data["state"].shape != (n, state_dim):
        error(f"state shape {data['state'].shape} != ({n}, {state_dim})")
    if data["next_state"].shape != (n, state_dim):
        error(f"next_state shape {data['next_state'].shape} != ({n}, {state_dim})")
    if data["actuator_ctrl"].shape != (n, actuator_dim):
        error(f"actuator_ctrl shape {data['actuator_ctrl'].shape} != ({n}, {actuator_dim})")
    for key in ("time", "next_time"):
        if data[key].shape != (n,):
            error(f"{key} shape {data[key].shape} != ({n},)")
    if data["image_index"].shape != (n,):
        error(f"image_index shape {data['image_index'].shape} != ({n},)")
    elif not np.issubdtype(data["image_index"].dtype, np.integer):
        error("image_index must be an integer array")
    if data["image_time"].shape != (images,):
        error(f"image_time shape {data['image_time'].shape} != ({images},)")

    shape_invalid = (
        data["state"].ndim != 2 or data["next_state"].ndim != 2
        or data["actuator_ctrl"].ndim != 2
        or data["time"].ndim != 1 or data["next_time"].ndim != 1
        or data["image_index"].ndim != 1 or data["image_time"].ndim != 1
    )
    if shape_invalid:
        error("trajectory arrays have invalid dimensionality")
        report.valid = False
        report.metrics = _base_metrics(data, samples, images)
        return report

    for key in ("time", "next_time", "state", "next_state", "actuator_ctrl", "image_time"):
        if key in data and not np.isfinite(data[key]).all():
            error(f"{key} contains non-finite values")

    if n > 1:
        time = data["time"]
        if not np.all(np.diff(time) > 0):
            error("time is not strictly increasing")
    if control_hz is not None:
        dt = 1.0 / control_hz
        if not np.allclose(data["next_time"] - data["time"], dt, atol=1e-7, rtol=0):
            error("next_time - time is not the control period")
        if n > 1 and not np.allclose(data["time"][1:], data["next_time"][:-1], atol=1e-7, rtol=0):
            error("control transitions are discontinuous in time")
    if n > 1 and not np.allclose(data["state"][1:], data["next_state"][:-1], atol=1e-7, rtol=0):
        error("adjacent state/next_state values are inconsistent")

    times = data["time"]
    duplicate_times = int(n - np.unique(times).size) if times.ndim == 1 else 0
    if duplicate_times:
        error(f"duplicate timestamps: {duplicate_times}")
    rows = np.column_stack([
        data["time"], data["next_time"], data["state"], data["next_state"],
        data["actuator_ctrl"],
    ])
    duplicate_rows = int(n - np.unique(rows, axis=0).shape[0]) if n else 0
    if duplicate_rows:
        error(f"duplicate transition rows: {duplicate_rows}")
    max_gap = float(np.max(np.diff(times))) if n > 1 else 0.0
    if control_hz is not None and n > 1 and max_gap > (1.0 / control_hz) * 1.5:
        error(f"dropped control frames: max gap {max_gap:.6f}s")

    indices = data["image_index"]
    if images:
        if (np.any(indices < 0) or np.any(indices >= images)):
            error("image_index out of range")
        if not np.all(np.diff(data["image_time"]) > 0):
            error("image_time is not strictly increasing")
        if camera_hz is not None:
            delay = data["next_time"] - data["image_time"][indices]
            if not np.isfinite(delay).all():
                error("image timestamps produce non-finite delays")
            elif np.any(delay < -1e-7) or np.any(delay > 1.0 / camera_hz + 1e-7):
                error("image timestamps are not aligned with control ticks")
    elif np.any(indices != -1):
        error("image_index references images although metadata.images is 0")

    missing_images = []
    images_dir = source / "images"
    expected_files = set()
    image_decoder = None
    if verify_images:
        try:
            from PIL import Image as image_decoder
        except ImportError:
            warn("PIL is not installed; only image existence was checked")
    if images:
        if not images_dir.is_dir():
            error("images directory is missing")
        else:
            for index in range(images):
                for camera in ("head", "wrist"):
                    name = f"{index:06d}_{camera}.png"
                    expected_files.add(name)
                    path = images_dir / name
                    if not path.exists():
                        missing_images.append(name)
                        continue
                    if image_decoder is not None:
                        try:
                            with image_decoder.open(path) as image:
                                image.verify()
                        except Exception as exc:
                            error(f"unreadable image {name}: {exc}")
            extra = sorted(p.name for p in images_dir.iterdir()
                           if p.is_file() and p.name not in expected_files)
            if extra:
                warn(f"extra image files not referenced by metadata: {len(extra)}")
    if missing_images:
        error(f"missing RGB frames: {len(missing_images)}")

    actions = data.get("actions")
    action_order = metadata.get("action_order")
    if actions is not None:
        if actions.ndim != 2 or actions.shape[0] != n:
            error(f"actions shape {actions.shape} must be ({n}, action_dim)")
        if not np.isfinite(actions).all():
            error("actions contains non-finite values")
        if not isinstance(action_order, (list, tuple)):
            error("actions present but action_order is missing")
        elif actions.ndim == 2 and actions.shape[1] != len(action_order):
            error(f"actions width {actions.shape[1]} != len(action_order) {len(action_order)}")
        elif "low-level" in str(metadata.get("action_semantics", "")).lower():
            warn("actions are present while action_semantics describes low-level control")
    elif isinstance(action_order, (list, tuple)):
        warn("action_order is present but actions array is absent")

    for field_name in PRIVILEGED_FIELDS:
        if field_name in data:
            array = data[field_name]
            if array.ndim < 1 or array.shape[0] != n:
                warn(f"privileged field {field_name} has unexpected shape {array.shape}")
            if not np.isfinite(array).all():
                warn(f"privileged field {field_name} contains non-finite values")
            declared = metadata.get("privileged_fields", [])
            if field_name not in declared:
                warn(f"privileged field {field_name} is not declared in metadata.privileged_fields")

    report.metrics = _base_metrics(data, samples, images)
    report.metrics.update({
        "duration_seconds": float(data["next_time"][-1] - data["time"][0]) if n else 0.0,
        "max_time_gap": max_gap,
        "duplicate_timestamps": duplicate_times,
        "duplicate_transitions": duplicate_rows,
        "missing_images": len(missing_images),
        "image_files": len(expected_files),
        "state_shape": list(data["state"].shape),
        "next_state_shape": list(data["next_state"].shape),
        "actuator_ctrl_shape": list(data["actuator_ctrl"].shape),
        "actions_shape": None if actions is None else list(actions.shape),
        "file_hashes": {
            "episode.json": hash_file(metadata_path),
            "trajectory.npz": hash_file(trajectory_path),
        },
    })
    if hash_images and images_dir.is_dir():
        report.metrics["image_hashes"] = {
            name: hash_file(images_dir / name) for name in sorted(expected_files)
            if (images_dir / name).exists()
        }
    if images and camera_hz is not None:
        try:
            report.metrics["image_alignment"] = alignment_report(
                data["next_time"], data["image_time"], camera_hz
            )
        except ValueError as exc:
            warn(f"image alignment summary unavailable: {exc}")

    report.valid = not errors
    if strict and errors:
        raise EpisodeValidationError(errors)
    return report


def _base_metrics(data, samples, images):
    return {
        "samples": samples,
        "images": images,
        "arrays": sorted(data.keys()),
    }


def assert_valid(report: ValidationReport) -> None:
    if not report.valid:
        raise EpisodeValidationError(report.errors)
