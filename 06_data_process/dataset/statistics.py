"""Dataset-level statistics and provenance summaries."""
from __future__ import annotations

from collections import Counter
from pathlib import Path

from .io import discover_processed, read_json, write_json

SUMMARY_SCHEMA = "dataset-summary-1.0"


def summarize_processed(root) -> dict:
    directories = discover_processed(root)
    entries = []
    totals = {
        "episodes": 0, "samples": 0, "duration_seconds": 0.0,
        "images": 0, "successes": 0, "failures": 0,
    }
    controllers = Counter()
    scenes = Counter()
    warnings = Counter()
    missing_images = 0
    duplicate_transitions = 0
    excluded = Counter()
    for directory in directories:
        report = read_json(directory / "report.json")
        quality = report.get("quality", {})
        totals["episodes"] += 1
        totals["samples"] += int(report.get("samples", 0))
        totals["duration_seconds"] += float(report.get("duration_seconds", 0.0))
        totals["images"] += int(report.get("images", 0))
        success = bool(report.get("result", {}).get("success", False))
        totals["successes" if success else "failures"] += 1
        controllers[str(report.get("controller"))] += 1
        scenes[str(report.get("scene_sha256"))] += 1
        missing_images += int(quality.get("missing_images", 0))
        duplicate_transitions += int(quality.get("duplicate_transitions", 0))
        for warning in report.get("warnings", []):
            warnings[str(warning)] += 1
        for field_name in report.get("excluded_privileged_fields", []):
            excluded[str(field_name)] += 1
        entries.append({
            "id": directory.name,
            "path": str(directory.resolve()),
            "samples": report.get("samples"),
            "duration_seconds": report.get("duration_seconds"),
            "images": report.get("images"),
            "success": success,
            "controller": report.get("controller"),
            "scene_sha256": report.get("scene_sha256"),
            "seed": report.get("seed"),
            "warnings": len(report.get("warnings", [])),
            "vla_training_dataset": report.get("vla_training_dataset", False),
        })
    totals["success_rate"] = (
        totals["successes"] / totals["episodes"] if totals["episodes"] else 0.0
    )
    return {
        "schema_version": SUMMARY_SCHEMA,
        "root": str(Path(root).resolve()),
        "totals": totals,
        "quality": {
            "missing_images": missing_images,
            "duplicate_transitions": duplicate_transitions,
            "warnings": dict(warnings),
            "excluded_privileged_fields": dict(excluded),
        },
        "by_controller": dict(controllers),
        "by_scene": dict(scenes),
        "episodes": entries,
    }


def write_summary(path, summary: dict):
    return write_json(path, summary)
