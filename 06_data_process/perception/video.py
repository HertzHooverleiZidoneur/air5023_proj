"""RGB video frame source for the 2026-11-28 TEAM-03 delivery."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class VideoInfo:
    path: Path
    frames: int
    fps: float
    width: int
    height: int
    camera: str = ""


class VideoFrameSource:
    """Sequential RGB frame reader with metadata validation."""

    def __init__(self, path, *, camera: str = "", expected_frames: int | None = None,
                 expected_fps: float | None = None):
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(f"Video not found: {self.path}")
        self.camera = camera
        self.capture = cv2.VideoCapture(str(self.path))
        if not self.capture.isOpened():
            raise ValueError(f"Cannot open video: {self.path}")
        self.info = VideoInfo(
            path=self.path,
            frames=int(round(self.capture.get(cv2.CAP_PROP_FRAME_COUNT))),
            fps=float(self.capture.get(cv2.CAP_PROP_FPS)),
            width=int(round(self.capture.get(cv2.CAP_PROP_FRAME_WIDTH))),
            height=int(round(self.capture.get(cv2.CAP_PROP_FRAME_HEIGHT))),
            camera=camera,
        )
        if expected_frames is not None and self.info.frames != expected_frames:
            raise ValueError(f"{self.path}: {self.info.frames} frames != {expected_frames}")
        if expected_fps is not None and abs(self.info.fps - expected_fps) > 1e-6:
            raise ValueError(f"{self.path}: fps {self.info.fps} != {expected_fps}")
        self._index = 0

    def __len__(self):
        return self.info.frames

    def __iter__(self):
        while True:
            frame = self.read_next()
            if frame is None:
                return
            yield frame

    def read_next(self):
        ok, frame = self.capture.read()
        if not ok:
            return None
        self._index += 1
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    def read_frame(self, index: int):
        capture = cv2.VideoCapture(str(self.path))
        try:
            capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
            ok, frame = capture.read()
            if not ok:
                raise IndexError(f"Cannot read frame {index} from {self.path}")
            return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        finally:
            capture.release()

    def reset(self):
        self.capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
        self._index = 0

    def close(self):
        self.capture.release()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
