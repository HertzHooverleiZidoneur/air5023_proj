"""TEAM-06 target estimate contract consumed by TEAM-01 and TEAM-02."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(frozen=True)
class TargetEstimate:
    """A visual target estimate.

    ``valid`` is the only field callers should branch on.  Invalid estimates
    deliberately keep ``position_world`` as ``None`` so a caller cannot
    accidentally use a stale or fabricated coordinate.
    """

    position_world: np.ndarray | None
    confidence: float
    timestamp: float
    valid: bool
    reason: str = ""
    camera: str = ""
    bbox_xywh: tuple[int, int, int, int] | None = None
    pixel_uv: tuple[float, float] | None = None
    depth_m: float | None = None
    frame: str = "world_z_up"
    label: str = ""
    schema_version: str = "1.0"

    def __post_init__(self):
        if self.position_world is not None:
            position = np.asarray(self.position_world, dtype=np.float64)
            if position.shape != (3,):
                raise ValueError("position_world must have shape (3,)")
            if not np.isfinite(position).all():
                raise ValueError("position_world must be finite")
            object.__setattr__(self, "position_world", position.copy())
        if not 0.0 <= float(self.confidence) <= 1.0:
            raise ValueError("confidence must be in [0, 1]")

    @classmethod
    def invalid(cls, *, reason: str, timestamp: float = 0.0, camera: str = "",
                confidence: float = 0.0, label: str = "") -> "TargetEstimate":
        return cls(position_world=None, confidence=confidence, timestamp=timestamp,
                   valid=False, reason=reason, camera=camera, label=label)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "valid": self.valid,
            "position_world": None if self.position_world is None else self.position_world.tolist(),
            "confidence": float(self.confidence),
            "timestamp": float(self.timestamp),
            "reason": self.reason,
            "camera": self.camera,
            "bbox_xywh": None if self.bbox_xywh is None else list(self.bbox_xywh),
            "pixel_uv": None if self.pixel_uv is None else list(self.pixel_uv),
            "depth_m": None if self.depth_m is None else float(self.depth_m),
            "frame": self.frame,
            "label": self.label,
        }
