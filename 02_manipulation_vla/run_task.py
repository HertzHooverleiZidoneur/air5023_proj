import argparse
from importlib import import_module
import json
from math import isfinite
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from project_bootstrap import activate
activate()


def load_factory(spec):
    module, separator, name = spec.partition(":")
    if not (module and separator and name):
        raise ValueError("Expected module:factory")
    return getattr(import_module(module), name)()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--goal-pose", nargs=3, type=float, metavar=("X", "Y", "YAW"),
                        help="Navigate to the task's single docking pose in the kitchen map (m, m, rad)")
    parser.add_argument("--dynamic-navigation", action="store_true",
                        help="Replan to the requested docking pose using live LiDAR")
    parser.add_argument("--profile", type=Path, help="Red-cup kitchen navigation profile for --goal-pose")
    parser.add_argument("--no-cameras", action="store_true", help="Physics-only diagnostic")
    parser.add_argument("--instruction", default="Navigate to the table and pick up the red cup.")
    parser.add_argument("--strategy", choices=("scripted", "visual", "vla", "hybrid"), default="scripted")
    parser.add_argument("--policy", help="module:factory for the vla or hybrid strategy")
    parser.add_argument("--policy-seconds", type=float, help="Override the VLA simulation-time budget")
    parser.add_argument("--target-provider", help="module:factory for an optional visual target provider")
    parser.add_argument("--output", type=Path, default=ROOT / "out/task")
    parser.add_argument("--linger", type=float, default=0, help="Keep GUI open after the task, seconds")
    args = parser.parse_args()
    if (args.dynamic_navigation or args.profile) and args.goal_pose is None:
        parser.error("--profile and --dynamic-navigation require --goal-pose X Y YAW")
    if args.goal_pose and not all(map(isfinite, args.goal_pose)):
        parser.error("--goal-pose requires finite map coordinates")
    uses_policy = args.strategy in {"vla", "hybrid"}
    if args.strategy != "scripted" and args.no_cameras:
        parser.error(f"The {args.strategy} strategy requires cameras")
    if uses_policy != bool(args.policy):
        parser.error("--policy module:factory must be used with --strategy vla or --strategy hybrid")
    if args.policy_seconds is not None:
        if not uses_policy:
            parser.error("--policy-seconds requires --strategy vla or --strategy hybrid")
        if not isfinite(args.policy_seconds) or args.policy_seconds <= 0:
            parser.error("--policy-seconds must be finite and positive")
    if args.target_provider and args.strategy not in {"visual", "hybrid"}:
        parser.error("--target-provider requires --strategy visual or --strategy hybrid")
    if args.headless:
        os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("NUMBA_CACHE_DIR", str(ROOT / ".cache/numba"))
    from robot.robot_interface import RobotInterface
    from tasks.pick_red_cup import run
    profile = None
    if args.goal_pose:
        from navigation.prototype import create_session, load_profile
        from navigation.tracking import Pose
        profile = load_profile(args.profile)
    scene = profile.scene if profile else ROOT / "scenes/kitchen/generated/kitchen.xml"
    if not scene.exists():
        parser.error(f"Generate the selected kitchen scene first: {scene}")
    metadata = json.loads(scene.with_name("metadata.json").read_text())
    execution_config = None
    if args.policy_seconds is not None:
        from configs import load
        budget = "hybrid_policy_timeout_seconds" if args.strategy == "hybrid" else "policy_timeout_seconds"
        execution_config = {**load("task_execution"), budget: args.policy_seconds}
    try:
        policy = load_factory(args.policy) if args.policy else None
        target_provider = load_factory(args.target_provider) if args.target_provider else None
    except (ImportError, AttributeError, TypeError, ValueError) as error:
        parser.error(f"Could not load task provider: {error}")
    with RobotInterface(scene, gui=not args.headless, realtime=not args.headless,
                        cameras=not args.no_cameras, sample_cameras_on_step=args.strategy != "hybrid") as robot:
        on_phase = None
        if robot.viewer:
            from manipulation.arm_controller import GRASP_CENTER
            from perception.camera import configure_overview
            with robot.viewer.lock():
                configure_overview(robot.viewer.cam)

            def on_phase(phase, _time):
                if phase == "policy_close":
                    with robot.viewer.lock():
                        robot.viewer.cam.lookat[:] = robot.data.body(GRASP_CENTER).xpos
                        robot.viewer.cam.distance = 1.6
                    robot.viewer.sync()

        navigation_session = goal_pose = None
        if profile:
            navigation_session = create_session(robot, profile, dynamic=args.dynamic_navigation)
            goal_pose = Pose(*args.goal_pose)
        result = run(robot, metadata, args.output, args.instruction, strategy=args.strategy,
                     navigation_session=navigation_session, goal_pose=goal_pose,
                     policy=policy, target_provider=target_provider, execution_config=execution_config,
                     on_phase=on_phase, record_target_truth=args.strategy != "hybrid")
        print(json.dumps(result, indent=2))
        if args.linger > 0:
            robot.hold(args.linger)
    return 0 if result["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
