"""Generic HSV red-region candidates used by bottle/cap detection.

This module is intentionally target-agnostic.  The round-table bottle detector
uses it for the small red cap; no cup-specific estimator is involved.
"""
from __future__ import annotations

import cv2
import numpy as np

DEFAULT_LOWER = (0, 110, 55)
DEFAULT_UPPER = (12, 255, 255)
DEFAULT_LOWER_2 = (168, 110, 55)
DEFAULT_UPPER_2 = (179, 255, 255)


def _mask(image, lower, upper, lower_2, upper_2):
    hsv = cv2.cvtColor(np.asarray(image, dtype=np.uint8), cv2.COLOR_RGB2HSV)
    mask = cv2.inRange(hsv, np.array(lower, dtype=np.uint8), np.array(upper, dtype=np.uint8))
    mask |= cv2.inRange(hsv, np.array(lower_2, dtype=np.uint8), np.array(upper_2, dtype=np.uint8))
    kernel = np.ones((3, 3), dtype=np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask


def detect_red_candidates(image, *, lower=DEFAULT_LOWER, upper=DEFAULT_UPPER,
                          lower_2=DEFAULT_LOWER_2, upper_2=DEFAULT_UPPER_2,
                          min_area=8, max_area_fraction=0.35):
    """Return red-region candidates sorted by an area/fill score.

    Each candidate keeps its boolean ``mask`` for optional geometric filtering.
    """
    image = np.asarray(image)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("image must be RGB uint8 HWC")
    height, width = image.shape[:2]
    mask = _mask(image, lower, upper, lower_2, upper_2)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    image_area = float(height * width)
    candidates = []
    for contour in contours:
        area = float(cv2.contourArea(contour))
        if area < min_area or area > max_area_fraction * image_area:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        if w <= 0 or h <= 0:
            continue
        fill = area / float(w * h)
        moments = cv2.moments(contour)
        if moments["m00"] > 0:
            cx = float(moments["m10"] / moments["m00"])
            cy = float(moments["m01"] / moments["m00"])
        else:
            cx, cy = float(x + w / 2), float(y + h / 2)
        candidate_mask = np.zeros_like(mask)
        cv2.drawContours(candidate_mask, [contour], -1, 255, thickness=cv2.FILLED)
        candidates.append({
            "bbox_xywh": (int(x), int(y), int(w), int(h)),
            "area_pixels": area,
            "centroid_uv": (cx, cy),
            "fill_ratio": float(fill),
            "aspect_ratio": float(max(w, h) / max(1, min(w, h))),
            "mask": candidate_mask.astype(bool),
            "score": float(area * fill),
        })
    candidates.sort(key=lambda item: item["score"], reverse=True)
    return candidates


def detect_red(image):
    """Backward-compatible JSON-safe red-region diagnostic."""
    candidates = detect_red_candidates(image, min_area=8)
    if not candidates:
        return None
    best = max(candidates, key=lambda item: item["area_pixels"])
    return {key: value for key, value in best.items() if key != "mask"}
