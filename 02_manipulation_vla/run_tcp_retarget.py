"""Run the G1-to-Stretch round-table grasp and placement, optionally navigating first."""

import argparse
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SCENE_DIR = ROOT / "scenes/round_table"
EXAMPLE = ROOT / "02_manipulation_vla/examples/g1_tcp_round_table"
NAVIGATION_PROFILE = ROOT / "01_navigation/maps/round_table/profile.json"


def _camera_view(camera):
    camera.lookat[:] = [3.51, -1.94, 0.67]
    camera.distance = 2.35
    camera.azimuth = 51
    camera.elevation = -24


def _navigate_to_dock(session, profile, output):
    from evaluate_navigation_prototype import NavigationEvaluation
    from evaluation.criteria import load_criteria

    output.mkdir()
    evaluation = NavigationEvaluation(session, profile, output)
    criteria = load_criteria()
    try:
        result = evaluation.run(["A"])
    except (RuntimeError, TimeoutError, ValueError, InterruptedError) as error:
        evaluation.save({"visits": evaluation.visits, "passed": False, "error": str(error)})
        raise

    arrival = result["visits"][0]
    passed = (not evaluation.contacts
              and arrival["position_error_m"] <= criteria.navigation_position_tolerance_metres
              and arrival["heading_error_rad"] <= criteria.navigation_heading_tolerance_radians)
    evaluation.save({**result, "passed": passed, "criteria": criteria.to_dict()})
    return {"passed": passed, "sim_time": arrival["sim_time"],
            "position_error_m": arrival["position_error_m"], "heading_error_rad": arrival["heading_error_rad"],
            "contact_pairs_at_control_ticks": sorted(evaluation.contacts)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    start = parser.add_mutually_exclusive_group()
    start.add_argument("--scene", type=Path, default=SCENE_DIR / "generated/kitchen_round_table.xml")
    start.add_argument("--navigate", action="store_true", help="Navigate to station A in the round-table navigation scene")
    parser.add_argument("--source", type=Path, default=EXAMPLE / "g1_tcp_source.npz")
    parser.add_argument("--dock", type=Path, help="Dock state for fixed-dock runs")
    parser.add_argument("--output", type=Path, required=True, help="New run directory")
    parser.add_argument("--no-support-projection", action="store_true")
    parser.add_argument("--no-release-adapt", action="store_true")
    parser.add_argument("--no-cameras", action="store_true", help="Skip head/wrist RGB recording for a fixed-dock run")
    view = parser.add_mutually_exclusive_group()
    view.add_argument("--gui", action="store_true", help="Watch at real-time speed in MuJoCo")
    view.add_argument("--render", action="store_true", help="Save an overview PNG per control step")
    args = parser.parse_args()
    if args.navigate and args.dock is not None:
        parser.error("--dock applies to fixed-dock runs")
    if args.output.exists():
        parser.error("Output directory already exists")
    record_rgb = not (args.navigate or args.no_cameras)
    if not args.gui and (record_rgb or args.render):
        os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("NUMBA_CACHE_DIR", str(ROOT / ".cache/numba"))
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib"))
    sys.path.insert(0, str(ROOT))
    from project_bootstrap import activate

    activate()
    import mujoco
    from configs import load
    from manipulation.tcp_retarget import ROUND_TABLE_INSTRUCTION, TcpReplay, restore_dock, run_retarget
    from navigation.prototype import load_profile, open_session
    from robot.robot_interface import RobotInterface
    from vla_episode import VLAEpisodeRecorder

    profile = load_profile(NAVIGATION_PROFILE) if args.navigate else None
    scene = profile.scene if profile else args.scene
    if not scene.is_file():
        script = "build_round_table_navigation.py" if profile else "build_round_table.py"
        parser.error(f"Generate the round-table scene first with 03_data_generate/{script}")
    replay = TcpReplay.load(args.source)
    args.output.mkdir(parents=True)
    metrics = {"source_sha256": hashlib.sha256(args.source.read_bytes()).hexdigest(),
               "start_mode": "navigate" if profile else "fixed_dock"}
    phase = "navigation" if profile else "setup"
    control_hz = load("robot")["control_hz"]
    try:
        context = (open_session(profile, viewer=args.gui, realtime=args.gui, position_tolerance=0.01)
                   if profile else RobotInterface(scene, gui=args.gui, realtime=args.gui, cameras=record_rgb,
                                                  camera_hz=control_hz, sample_cameras_on_step=False))
        with context as run:
            if profile:
                robot = run.robot
                navigation = _navigate_to_dock(run, profile, args.output / "navigation")
                metrics["navigation"] = navigation
                if not navigation["passed"]:
                    raise RuntimeError("Station A did not pass the navigation handoff checks. See navigation/metrics.json.")
            else:
                robot = run
                restore_dock(robot, args.dock or SCENE_DIR / "dock.json")
            phase = "manipulation"
            if robot.viewer:
                with robot.viewer.lock():
                    _camera_view(robot.viewer.cam)
            camera = None
            frames = args.output / "frames"
            if args.render:
                from PIL import Image

                camera = mujoco.MjvCamera()
                _camera_view(camera)
                frames.mkdir()
            video = mujoco.Renderer(robot.model, height=480, width=640) if camera else nullcontext()
            episode = VLAEpisodeRecorder(args.output, control_hz, ROUND_TABLE_INSTRUCTION) if record_rgb else nullcontext()
            with video as renderer, episode as recorder, (args.output / "trajectory.jsonl").open("w", encoding="utf-8") as trace:
                frame = 0

                def record(sample):
                    nonlocal frame
                    trace.write(json.dumps(sample) + "\n")
                    if renderer is not None:
                        renderer.update_scene(robot.data, camera)
                        Image.fromarray(renderer.render()).save(frames / f"{frame:05d}.png", compress_level=2)
                        frame += 1

                metrics.update(run_retarget(robot, replay, support_projection=not args.no_support_projection,
                                            release_adapt=not args.no_release_adapt, on_sample=record,
                                            on_transition=recorder.record if recorder is not None else None))
                if recorder is not None:
                    recorder.finish(metrics)
    except (RuntimeError, TimeoutError, ValueError, InterruptedError) as error:
        metrics.update(passed=False, error=str(error))
    if not metrics["passed"]:
        metrics["failure_stage"] = phase
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    return 0 if metrics["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
