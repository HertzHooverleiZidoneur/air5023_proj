#!/usr/bin/env python3
"""Capture Isaac Sim RTX frames at the Newton replay's original timestamps."""

import argparse
import hashlib
import json
import math
import shutil
import subprocess
from importlib.metadata import version
from pathlib import Path


CAMERA_PATH = "/World/ReferenceFront"


def encode_video(ffmpeg, frames_dir, fps, destination):
    subprocess.run(
        [str(ffmpeg), "-hide_banner", "-nostdin", "-loglevel", "error", "-n", "-framerate", str(fps),
         "-i", str(frames_dir / "frame-%06d.png"), "-map", "0:v:0", "-an", "-c:v", "libx264",
         "-preset", "slow", "-crf", "18", "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
         "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "-color_range", "tv",
         "-movflags", "+faststart", str(destination)],
        check=True,
    )


def capture(args):
    import carb.settings
    import numpy as np
    import omni.kit.app
    import omni.replicator.core as rep
    import omni.timeline
    import omni.usd
    from PIL import Image
    from pxr import UsdGeom

    settings = carb.settings.get_settings()
    settings.set("/app/player/playSimulations", False)
    settings.set("/rtx/hydra/readTransformsFromFabricInRenderDelegate", False)
    settings.set("/rtx/post/dlss/execMode", 2)
    context = omni.usd.get_context()
    if not context.open_stage(str(args.source)):
        raise RuntimeError(f"Isaac Sim could not open {args.source}")
    stage = context.get_stage()
    camera = stage.GetPrimAtPath(CAMERA_PATH)
    if not camera or not camera.IsA(UsdGeom.Camera):
        raise ValueError("The replay USD has no demo camera")
    fps = int(stage.GetTimeCodesPerSecond())
    start, end = int(stage.GetStartTimeCode()), int(stage.GetEndTimeCode())
    frame_count = end - start + 1
    frame_count = min(frame_count, args.frames) if args.frames is not None else frame_count
    if frame_count < 1 or fps <= 0:
        raise ValueError("The replay USD has no valid timeline")

    frames_dir = args.output / "frames"
    frames_dir.mkdir()
    rep.orchestrator.set_capture_on_play(False)
    product = rep.create.render_product(CAMERA_PATH, (args.width, args.height))
    rgb = rep.AnnotatorRegistry.get_annotator("rgb", device="cpu")
    rgb.attach([product])
    app = omni.kit.app.get_app()
    timeline = omni.timeline.get_timeline_interface()
    timeline.pause()
    try:
        for index in range(frame_count):
            t = (start + index) / fps
            timeline.set_current_time(t)
            timeline.commit()
            # The render product stays active while the USD timeline is paused on each recorded sample.
            for _ in range(12 if index == 0 else 2):
                app.update()
            if not math.isclose(timeline.get_current_time(), t, abs_tol=1e-6):
                raise RuntimeError(f"Isaac Sim timeline did not stay at the sampled time {t:.6f}s")
            frame = np.asarray(rgb.get_data())[..., :3]
            if frame.shape != (args.height, args.width, 3) or frame.dtype != np.uint8:
                raise RuntimeError(f"Unexpected camera output: {frame.shape}, {frame.dtype}")
            if int(frame.max()) - int(frame.min()) < 12:
                raise RuntimeError(f"Blank RTX frame at t={t:.3f}s")
            Image.fromarray(frame).save(frames_dir / f"frame-{index:06d}.png", compress_level=2)
            if index % fps == 0 or index == frame_count - 1:
                print(f"[rtx] t={t:.3f}s frame={index + 1}/{frame_count}", flush=True)
    finally:
        rgb.detach([product])
        product.destroy()
        timeline.pause()

    with args.source.open("rb") as source:
        source_hash = hashlib.file_digest(source, "sha256").hexdigest()
    return {
        "isaacsim_version": version("isaacsim"), "render_api": "Isaac Sim RTX / Replicator RGB",
        "source_sha256": source_hash, "size_px": [args.width, args.height], "fps": fps,
        "frames": frame_count, "first_time_s": start / fps, "last_time_s": (start + frame_count - 1) / fps,
        "duration_s": frame_count / fps,
    }


def main():
    from isaaclab.app import add_launcher_args, launch_simulation

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Newton replay USD exported by run_tabletop_demo.py")
    parser.add_argument("--output", type=Path, required=True, help="New video output directory")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--frames", type=int, help="Optional prefix length for render previews")
    parser.add_argument("--ffmpeg", type=Path, default=shutil.which("ffmpeg"), help="Encoder executable")
    add_launcher_args(parser)
    args = parser.parse_args()
    if min(args.width, args.height) <= 0 or args.width % 2 or args.height % 2:
        parser.error("provide positive even frame dimensions")
    if args.frames is not None and args.frames < 1:
        parser.error("provide a positive preview frame count")
    if args.ffmpeg is None:
        parser.error("provide an FFmpeg executable with --ffmpeg or add it to PATH")
    args.ffmpeg = Path(args.ffmpeg).resolve(strict=True)
    args.source = args.source.resolve(strict=True)
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    args.enable_cameras = True
    args.require_kit = True

    from isaaclab_newton.physics import NewtonCfg

    # This selects the Kit launch profile. Only rendering runs in this process.
    with launch_simulation(NewtonCfg(), args):
        report = capture(args)
        video = args.output / "tabletop_demo.mp4"
        encode_video(args.ffmpeg, args.output / "frames", report["fps"], video)
        with video.open("rb") as encoded:
            report["video_sha256"] = hashlib.file_digest(encoded, "sha256").hexdigest()
        (args.output / "render.json").write_text(json.dumps(report, indent=2) + "\n")
        print(f"[rtx] Encoded {video}", flush=True)


if __name__ == "__main__":
    main()
