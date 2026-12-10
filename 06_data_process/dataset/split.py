"""Deterministic episode-level train/validation/test splits.

Splitting by episode (not by transition) prevents frames from the same
trajectory leaking across train/validation/test.
"""
from __future__ import annotations

import random
from pathlib import Path

from .contract import SPLIT_SCHEMA
from .io import discover_episodes, discover_processed, episode_id, read_json, write_json


def _raw_record(path: Path) -> dict:
    metadata = read_json(path / "episode.json")
    return {
        "id": episode_id(path),
        "path": str(path.resolve()),
        "samples": int(metadata.get("samples", 0)),
        "success": bool(metadata.get("result", {}).get("success", False)),
        "scene_sha256": metadata.get("scene_sha256"),
        "controller": metadata.get("controller"),
    }


def _processed_record(path: Path) -> dict:
    report = read_json(path / "report.json")
    return {
        "id": report.get("episode_id") or path.name,
        "path": str(path.resolve()),
        "samples": int(report.get("samples", 0)),
        "success": bool(report.get("result", {}).get("success", False)),
        "scene_sha256": report.get("scene_sha256"),
        "controller": report.get("controller"),
    }


def _allocate(n: int, train: float, val: float, test: float):
    if n <= 0:
        return 0, 0, 0
    if n < 3:
        return n, 0, 0
    n_train = max(1, int(round(n * train)))
    n_val = int(round(n * val))
    if n_train + n_val > n:
        n_val = max(0, n - n_train)
    n_test = n - n_train - n_val
    if n_test < 0:
        n_val += n_test
        n_test = 0
    if n_val < 0:
        n_train += n_val
        n_val = 0
    n_test = n - n_train - n_val
    return n_train, n_val, n_test


def split_records(records, *, seed: int = 7, train: float = 0.8,
                  val: float = 0.1, test: float = 0.1) -> dict:
    if min(train, val, test) < 0:
        raise ValueError("Split ratios must be non-negative")
    if abs((train + val + test) - 1.0) > 1e-6:
        raise ValueError("Split ratios must sum to 1")
    records = [dict(record) for record in records]
    ids = [record["id"] for record in records]
    if len(set(ids)) != len(ids):
        raise ValueError("Episode ids must be unique; add episode_id to metadata or rename directories")
    order = list(range(len(records)))
    random.Random(seed).shuffle(order)
    n_train, n_val, _ = _allocate(len(order), train, val, test)
    assignments = {}
    for position, index in enumerate(order):
        if position < n_train:
            split = "train"
        elif position < n_train + n_val:
            split = "val"
        else:
            split = "test"
        assignments[records[index]["id"]] = split
    entries = []
    for record in records:
        entry = dict(record)
        entry["split"] = assignments[record["id"]]
        entries.append(entry)
    entries.sort(key=lambda item: item["id"])
    counts = {name: sum(entry["split"] == name for entry in entries)
              for name in ("train", "val", "test")}
    return {
        "schema_version": SPLIT_SCHEMA,
        "seed": int(seed),
        "ratios": {"train": train, "val": val, "test": test},
        "episodes": entries,
        "counts": counts,
        "rules": {
            "unit": "episode",
            "leakage": "an episode is assigned to exactly one split",
        },
    }


def split_episodes(episodes, *, seed: int = 7, train: float = 0.8,
                   val: float = 0.1, test: float = 0.1) -> dict:
    return split_records([_raw_record(Path(path)) for path in episodes],
                         seed=seed, train=train, val=val, test=test)


def split_from_root(root, *, seed: int = 7, train: float = 0.8,
                    val: float = 0.1, test: float = 0.1) -> dict:
    return split_episodes(discover_episodes(root), seed=seed, train=train, val=val, test=test)


def split_processed(root, *, seed: int = 7, train: float = 0.8,
                    val: float = 0.1, test: float = 0.1) -> dict:
    return split_records([_processed_record(Path(path)) for path in discover_processed(root)],
                         seed=seed, train=train, val=val, test=test)


def write_split(path, split: dict) -> Path:
    return write_json(path, split)


def load_split(path) -> dict:
    return read_json(path)


def assert_no_leakage(split: dict) -> None:
    seen = {}
    for entry in split["episodes"]:
        episode = entry["id"]
        assigned = entry["split"]
        if episode in seen and seen[episode] != assigned:
            raise ValueError(f"Episode {episode} appears in multiple splits")
        seen[episode] = assigned


def split_episode_ids(split: dict, name: str) -> list[str]:
    return [entry["id"] for entry in split["episodes"] if entry["split"] == name]
