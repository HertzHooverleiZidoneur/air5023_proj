"""TEAM-06.1 RGB-only bottle target for the 2026-11-28 delivery.

The delivery videos have no depth channel.  The round-table bottle is
identified by its small red cap; the estimator returns a 2D target with
``frame="camera_pixel"`` and ``position_world=None``.  It does not invent a
world coordinate from privileged ``pos`` data.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .red_region import DEFAULT_LOWER, DEFAULT_LOWER_2, DEFAULT_UPPER, DEFAULT_UPPER_2
from .red_region import detect_red_candidates
from .target import TargetEstimate


@dataclass(frozen=True)
class BottleEstimatorConfig:
    label: str = "bottle"
    hsv_lower: tuple[int, int, int] = DEFAULT_LOWER
    hsv_upper: tuple[int, int, int] = DEFAULT_UPPER
    hsv_lower_2: tuple[int, int, int] = DEFAULT_LOWER_2
    hsv_upper_2: tuple[int, int, int] = DEFAULT_UPPER_2
    min_area_px: int = 30
    max_area_px: int = 600
    max_area_fraction: float = 0.02
    min_fill_ratio: float = 0.45
    max_aspect_ratio: float = 3.0
    expected_cap_area_px: float = 90.0
    min_confidence: float = 0.35

    @classmethod
    def from_mapping(cls, mapping: dict | None):
        if not mapping:
            return cls()
        fields = {field.name for field in cls.__dataclass_fields__.values()}
        values = {key: value for key, value in mapping.items() if key in fields}
        for key in ("hsv_lower", "hsv_upper", "hsv_lower_2", "hsv_upper_2"):
            if key in values:
                values[key] = tuple(int(v) for v in values[key])
        return cls(**values)


class BottleEstimator:
    def __init__(self, config: BottleEstimatorConfig | None = None):
        self.config = config or BottleEstimatorConfig()

    def estimate(self, image, *, timestamp: float = 0.0,
                 camera: str = "head") -> TargetEstimate:
        cfg = self.config
        image = np.asarray(image)
        if image.ndim != 3 or image.shape[2] != 3:
            return TargetEstimate.invalid(reason="invalid_rgb", timestamp=timestamp,
                                          camera=camera, label=cfg.label)
        candidates = detect_red_candidates(
            image,
            lower=cfg.hsv_lower, upper=cfg.hsv_upper,
            lower_2=cfg.hsv_lower_2, upper_2=cfg.hsv_upper_2,
            min_area=cfg.min_area_px, max_area_fraction=cfg.max_area_fraction,
        )
        if not candidates:
            return TargetEstimate.invalid(reason="no_red_cap", timestamp=timestamp,
                                          camera=camera, label=cfg.label)

        best = None
        rejected = []
        for candidate in candidates:
            area = float(candidate["area_pixels"])
            if area > cfg.max_area_px:
                rejected.append("cap_too_large")
                continue
            if candidate["aspect_ratio"] > cfg.max_aspect_ratio:
                rejected.append("cap_aspect")
                continue
            if candidate["fill_ratio"] < cfg.min_fill_ratio:
                rejected.append("cap_fill")
                continue
            size_score = min(1.0, area / max(cfg.expected_cap_area_px, 1e-6)) \
                if area <= cfg.expected_cap_area_px else \
                max(0.0, cfg.expected_cap_area_px / area)
            confidence = float(np.clip(
                0.55 * float(candidate["fill_ratio"]) + 0.45 * size_score, 0.0, 1.0
            ))
            if confidence < cfg.min_confidence:
                rejected.append("low_confidence")
                continue
            if best is None or confidence > best.confidence:
                x, y, w, h = candidate["bbox_xywh"]
                best = TargetEstimate(
                    position_world=None,
                    confidence=confidence,
                    timestamp=float(timestamp),
                    valid=True,
                    reason="rgb_red_cap",
                    camera=camera,
                    bbox_xywh=(int(x), int(y), int(w), int(h)),
                    pixel_uv=candidate["centroid_uv"],
                    depth_m=None,
                    frame="camera_pixel",
                    label=cfg.label,
                )
        if best is not None:
            return best
        reason = "rejected_candidates"
        if rejected:
            reason = f"rejected_candidates:{','.join(sorted(set(rejected)))}"
        return TargetEstimate.invalid(reason=reason, timestamp=timestamp,
                                      camera=camera, label=cfg.label)
