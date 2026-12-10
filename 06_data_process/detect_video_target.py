"""TEAM-06.1 RGB-only target detection over the 2026-11-28 delivery videos.

This is the video-based 06.1 path for the round-table bottle delivery.  It
writes per-frame detections with ``frame="camera_pixel"`` because the delivery
has no depth channel; no privileged bottle position is read.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import yaml

from perception.bottle import BottleEstimator, BottleEstimatorConfig
from perception.video import VideoFrameSource

VIDEO_FILES = {
    "head": "d435i_camera_rgb.mp4",
    "wrist": "d405_rgb.mp4",
}


def _overlay(image, target):
    canvas = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
    if target.bbox_xywh is not None:
        x, y, w, h = target.bbox_xywh
        cv2.rectangle(canvas, (x, y), (x + w, y + h), (0, 255, 0), 1)
    label = f"{target.label}: {target.valid} {target.confidence:.2f}"
    cv2.putText(canvas, label, (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                (0, 255, 0) if target.valid else (0, 0, 255), 1)
    return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)


def _episodes(input_root: Path):
    if (input_root / "motion.npz").exists():
        return [input_root]
    return sorted(path for path in input_root.iterdir()
                  if path.is_dir() and (path / "motion.npz").exists())


def _process_camera(episode: Path, camera: str, timestamps: np.ndarray,
                    estimator: BottleEstimator, output: Path, overlay_every: int) -> dict:
    video_path = episode / VIDEO_FILES[camera]
    source = VideoFrameSource(video_path, camera=camera,
                              expected_frames=len(timestamps), expected_fps=20.0)
    total = 0
    valid = 0
    confidences = []
    first_valid = None
    last_valid = None
    bbox_centres = []
    overlay_dir = output / "overlays"
    if overlay_every > 0:
        overlay_dir.mkdir()
    detection_path = output / f"perception_{camera}.jsonl"
    try:
        with detection_path.open("w", encoding="utf-8") as stream:
            for index, frame in enumerate(source):
                timestamp = float(timestamps[index])
                target = estimator.estimate(frame, timestamp=timestamp, camera=camera)
                record = {
                    "frame_index": index,
                    "timestamp": timestamp,
                    "target": target.to_dict(),
                }
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                total += 1
                if target.valid:
                    valid += 1
                    confidences.append(target.confidence)
                    if first_valid is None:
                        first_valid = index
                    last_valid = index
                    if target.pixel_uv is not None:
                        bbox_centres.append(target.pixel_uv)
                if overlay_every > 0 and index % overlay_every == 0:
                    from PIL import Image
                    Image.fromarray(_overlay(frame, target)).save(
                        overlay_dir / f"{index:06d}_{camera}.png"
                    )
    finally:
        source.close()
    return {
        "camera": camera,
        "video": str(video_path.relative_to(episode)),
        "frames": total,
        "valid_frames": valid,
        "valid_ratio": valid / total if total else 0.0,
        "first_valid_frame": first_valid,
        "last_valid_frame": last_valid,
        "mean_confidence": float(np.mean(confidences)) if confidences else 0.0,
        "max_confidence": float(np.max(confidences)) if confidences else 0.0,
        "median_pixel_uv": (
            [float(np.median([p[0] for p in bbox_centres])),
             float(np.median([p[1] for p in bbox_centres]))]
            if bbox_centres else None
        ),
        "frame": "camera_pixel",
        "position_world_available": False,
        "detections": str(detection_path.relative_to(output)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("scenes/episodes"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--camera", choices=("head", "wrist", "both"), default="head")
    parser.add_argument("--config", type=Path,
                        default=Path(__file__).resolve().parent / "configs/perception.yaml")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--overlay-every", type=int, default=0)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output exists; choose a new directory: {args.output}")
    config = yaml.safe_load(args.config.read_text())
    estimator = BottleEstimator(BottleEstimatorConfig.from_mapping(config.get("bottle", {})))
    episodes = _episodes(args.input)
    if args.limit is not None:
        episodes = episodes[:args.limit]
    if not episodes:
        parser.error(f"No delivery episodes under {args.input}")
    cameras = ("head", "wrist") if args.camera == "both" else (args.camera,)
    args.output.mkdir(parents=True)
    global_summary = []
    for episode in episodes:
        with np.load(episode / "motion.npz", allow_pickle=False) as archive:
            timestamps = np.asarray(archive["timestamp"], dtype=np.float64)
        episode_output = args.output / episode.name
        episode_output.mkdir()
        summaries = []
        for camera in cameras:
            summary = _process_camera(episode, camera, timestamps, estimator,
                                      episode_output, args.overlay_every)
            summaries.append(summary)
            print(json.dumps({"episode": episode.name, **summary}, ensure_ascii=False))
        summary = {
            "episode": episode.name,
            "samples": len(timestamps),
            "cameras": {item["camera"]: item for item in summaries},
        }
        (episode_output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        global_summary.append(summary)
    (args.output / "summary.json").write_text(json.dumps({
        "schema_version": "rgb-target-perception-1.0",
        "source": str(args.input.resolve()),
        "target_label": estimator.config.label,
        "frame": "camera_pixel",
        "depth_available": False,
        "episodes": global_summary,
    }, indent=2) + "\n")
    total = sum(item["samples"] for item in global_summary)
    print(json.dumps({"output": str(args.output), "episodes": len(global_summary),
                      "samples": total}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
