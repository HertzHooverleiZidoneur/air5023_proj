"""Timestamp alignment helpers for 10 Hz RGB and 20 Hz control ticks."""
from __future__ import annotations

import numpy as np


def nearest_prior_index(times, target_time):
    """Return (index, delay) for the newest sample at or before target_time."""
    times = np.asarray(times, dtype=np.float64)
    if times.ndim != 1 or len(times) == 0:
        return None, float("inf")
    target = float(target_time)
    index = int(np.searchsorted(times, target, side="right") - 1)
    if index < 0:
        return None, float("inf")
    return index, target - float(times[index])


def align_image_indices(control_next_times, image_times, max_delay):
    """Assign each control tick the newest preceding image within max_delay."""
    if max_delay < 0:
        raise ValueError("max_delay must be non-negative")
    indices = []
    delays = []
    for tick in np.asarray(control_next_times, dtype=np.float64):
        index, delay = nearest_prior_index(image_times, tick)
        if index is None:
            raise ValueError(f"No image at or before control time {tick}")
        if delay > max_delay + 1e-7:
            raise ValueError(f"Image delay {delay:.6f}s exceeds {max_delay:.6f}s at {tick}")
        indices.append(index)
        delays.append(delay)
    return np.asarray(indices, dtype=np.int64), np.asarray(delays, dtype=np.float64)


def alignment_report(control_next_times, image_times, camera_hz):
    indices, delays = align_image_indices(control_next_times, image_times, 1.0 / camera_hz)
    return {
        "samples": int(len(indices)),
        "images_used": int(len(np.unique(indices))) if len(indices) else 0,
        "max_delay_seconds": float(delays.max()) if len(delays) else 0.0,
        "mean_delay_seconds": float(delays.mean()) if len(delays) else 0.0,
        "indices": indices.tolist(),
    }
