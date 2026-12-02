"""Normalization statistics for exported model datasets."""
from __future__ import annotations

import numpy as np

from .io import write_json

NORMALIZATION_SCHEMA = "normalization-1.0"


def array_stats(values, *, epsilon: float = 1e-8) -> dict:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim == 1:
        array = array[:, None]
    if array.size == 0:
        raise ValueError("Cannot compute normalization statistics from an empty array")
    mean = array.mean(axis=0)
    std = array.std(axis=0)
    safe_std = np.where(std < epsilon, 1.0, std)
    return {
        "count": int(array.shape[0]),
        "dim": int(array.shape[1]),
        "mean": mean.tolist(),
        "std": std.tolist(),
        "safe_std": safe_std.tolist(),
        "min": array.min(axis=0).tolist(),
        "max": array.max(axis=0).tolist(),
        "epsilon": epsilon,
    }


def build_normalization(state, actions, *, train_episodes, image_stats=None) -> dict:
    payload = {
        "schema_version": NORMALIZATION_SCHEMA,
        "source": "train split only",
        "train_episodes": list(train_episodes),
        "state": array_stats(state),
        "action": array_stats(actions),
    }
    if image_stats is not None:
        payload["image"] = image_stats
    return payload


def write_normalization(path, payload: dict):
    return write_json(path, payload)


def normalize(array, stats: dict) -> np.ndarray:
    values = np.asarray(array, dtype=np.float64)
    mean = np.asarray(stats["mean"], dtype=np.float64)
    std = np.asarray(stats["safe_std"], dtype=np.float64)
    return (values - mean) / std


def denormalize(array, stats: dict) -> np.ndarray:
    values = np.asarray(array, dtype=np.float64)
    mean = np.asarray(stats["mean"], dtype=np.float64)
    std = np.asarray(stats["safe_std"], dtype=np.float64)
    return values * std + mean
