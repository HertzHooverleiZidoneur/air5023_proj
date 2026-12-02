"""Small filesystem/JSON/NPZ helpers for TEAM-06 dataset tooling."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


def read_json(path) -> dict:
    return json.loads(Path(path).read_text())


def write_json(path, payload) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    return path


def hash_file(path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_episode(source):
    source = Path(source)
    metadata = read_json(source / "episode.json")
    with np.load(source / "trajectory.npz", allow_pickle=False) as archive:
        data = {name: archive[name].copy() for name in archive.files}
    return metadata, data


def discover_episodes(root):
    """Return raw episode directories (each containing episode.json)."""
    root = Path(root)
    if (root / "episode.json").exists():
        return [root]
    if not root.exists():
        raise FileNotFoundError(f"Dataset path does not exist: {root}")
    return sorted(
        path for path in root.iterdir()
        if path.is_dir() and (path / "episode.json").exists()
    )


def discover_processed(root):
    """Return processed episode directories (report.json + transitions.npz)."""
    root = Path(root)
    if (root / "report.json").exists() and (root / "transitions.npz").exists():
        return [root]
    if not root.exists():
        raise FileNotFoundError(f"Processed path does not exist: {root}")
    return sorted(
        path for path in root.iterdir()
        if path.is_dir() and (path / "report.json").exists() and (path / "transitions.npz").exists()
    )


def ensure_new_directory(path) -> Path:
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"Output exists; choose a new directory: {path}")
    path.mkdir(parents=True)
    return path


def episode_id(path) -> str:
    path = Path(path)
    metadata_path = path / "episode.json" if path.is_dir() else None
    if metadata_path and metadata_path.exists():
        metadata = read_json(metadata_path)
        value = metadata.get("episode_id")
        if value:
            return str(value)
    return path.name
