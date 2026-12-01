#!/usr/bin/env python3
"""Run the G1/Revo2 tabletop example in Newton and record a USD replay."""

import argparse
import hashlib
import json
import os
from collections import Counter
from importlib.metadata import version
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ROBOT = ROOT / ".cache/robot-candidates/g1-revo2-v2/newton.usda"
WORKCELL = ROOT / "scenes/tabletop/workcell.usda"
MAPPING = ROOT / "evidence/phase01/joint_mapping.json"
FPS = 24
PHYSICS_HZ = 240
PELVIS_HEIGHT = 0.80
ARM_AXES = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")
READY_LEFT = (-0.25, 0.35, 0.00, 0.35, -0.35, -0.10, 0.00)
LIFT_LEFT = (-0.85, 0.35, 0.00, 0.85, -0.35, 0.00, 0.00)
MIRROR = (1, -1, -1, 1, -1, 1, -1)
READY_RIGHT = tuple(angle * sign for angle, sign in zip(READY_LEFT, MIRROR, strict=True))
LIFT_RIGHT = tuple(angle * sign for angle, sign in zip(LIFT_LEFT, MIRROR, strict=True))
SWEEP_START = (-0.318, -0.330, -0.234, 0.295, -1.304, -0.222, 0.093)
SWEEP_MID = (-0.720, -0.368, -0.173, 1.013, -1.396, -0.240, -0.237)
SWEEP_END = (-0.973, -0.281, -0.500, 1.420, -1.802, -0.158, -0.375)

# Each row is time, left arm, right arm, left closure, right closure.
# Closure scales each of the six driver ranges for that hand.
KEYFRAMES = (
    (0.00, READY_LEFT, READY_RIGHT, 0.00, 0.00),
    (0.55, READY_LEFT, READY_RIGHT, 0.00, 0.00),
    (1.35, LIFT_LEFT, LIFT_RIGHT, 0.00, 0.00),
    (2.15, LIFT_LEFT, LIFT_RIGHT, 0.65, 0.00),
    (2.50, LIFT_LEFT, LIFT_RIGHT, 0.65, 0.00),
    (3.30, LIFT_LEFT, LIFT_RIGHT, 0.00, 0.65),
    (3.65, LIFT_LEFT, LIFT_RIGHT, 0.00, 0.65),
    (4.45, READY_LEFT, SWEEP_START, 0.00, 0.00),
    (5.15, READY_LEFT, SWEEP_MID, 0.00, 0.00),
    (5.90, READY_LEFT, SWEEP_END, 0.00, 0.00),
    (6.35, READY_LEFT, SWEEP_END, 0.00, 0.00),
    (7.10, READY_LEFT, SWEEP_MID, 0.00, 0.00),
    (7.75, READY_LEFT, SWEEP_START, 0.00, 0.00),
    (8.45, READY_LEFT, READY_RIGHT, 0.00, 0.00),
    (9.00, READY_LEFT, READY_RIGHT, 0.00, 0.00),
)

CAMERAS = (
    (0, (1.98, -2.14, 1.57), (0.26, 0.0, 0.67)),
    (20, (1.43, -1.10, 1.49), (0.30, 0.0, 1.04)),
    (105, (1.22, -0.86, 1.37), (0.44, -0.12, 0.93)),
    (199, (1.98, -2.14, 1.57), (0.26, 0.0, 0.67)),
)


def read_mapping():
    mapping = json.loads(MAPPING.read_text())
    return mapping["body"]["combined_urdf_limits"], {
        side: mapping["combined_hands"][side]["channels"] for side in ("left", "right")
    }


def pose(body, hands, left, right, left_close, right_close):
    targets = dict.fromkeys(body, 0.0)
    for side, arm, closure in (("left", left, left_close), ("right", right, right_close)):
        for axis, angle in zip(ARM_AXES, arm, strict=True):
            name = f"{side}_{axis}_joint"
            limits = body[name]
            if not limits["lower"] <= angle <= limits["upper"]:
                raise ValueError(f"Authored pose exceeds the robot limit for {name}")
            targets[name] = angle
        for channel in hands[side]:
            lower, upper = channel["model_command_range_rad"]
            targets[channel["joint"]] = lower + closure * (upper - lower)
    return targets


def joint_commands(body, hands, steps):
    import numpy as np

    targets = [pose(body, hands, *key[1:]) for key in KEYFRAMES]
    names = tuple(targets[0])
    keys = np.asarray([[target[name] for name in names] for target in targets], dtype=np.float32)
    key_times = np.asarray([key[0] for key in KEYFRAMES])
    times = np.arange(1, steps + 1) / PHYSICS_HZ
    before = np.clip(key_times.searchsorted(times, side="right") - 1, 0, len(keys) - 2)
    blend = np.clip((times - key_times[before]) / (key_times[before + 1] - key_times[before]), 0, 1)
    blend = (blend**2 * (3 - 2 * blend)).astype(np.float32)[:, None]
    positions = keys[before] + blend * (keys[before + 1] - keys[before])
    return names, targets[0], positions


def group_actuator(limits, stiffness, damping, armature):
    from isaaclab.actuators import ImplicitActuatorCfg

    return ImplicitActuatorCfg(
        joint_names_expr=list(limits),
        stiffness=stiffness,
        damping=damping,
        armature=armature,
        joint_effort_limit={name: data["effort"] for name, data in limits.items()},
        joint_velocity_limit={name: data["velocity"] for name, data in limits.items()},
    )


def export_scene(stage, destination, body_paths, motion):
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    camera = UsdGeom.Camera.Define(stage, "/World/DemoCamera")
    camera.CreateFocalLengthAttr(25.0)
    camera.CreateHorizontalApertureAttr(32.0)
    camera.CreateVerticalApertureAttr(18.0)
    camera.CreateClippingRangeAttr(Gf.Vec2f(0.04, 100.0))
    matrices = [Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(0, 0, 1)).GetInverse()
                for _, eye, target in CAMERAS]
    camera.AddTransformOp().Set(matrices[0])
    scene_path = destination / "tabletop_scene.usd"
    if not stage.Export(str(scene_path), addSourceFileComment=False):
        raise RuntimeError("USD stage export failed")

    # Keep the physical scene unchanged. Playback uses Newton's sampled rigid-body transforms.
    replay = Usd.Stage.Open(str(scene_path))
    last_frame = len(motion) - 1
    replay.SetTimeCodesPerSecond(FPS)
    replay.SetFramesPerSecond(FPS)
    replay.SetStartTimeCode(0)
    replay.SetEndTimeCode(last_frame)
    camera_op = UsdGeom.Xformable(replay.GetPrimAtPath("/World/DemoCamera")).GetOrderedXformOps()[0]
    previous = matrices[0]
    for (frame, _, _), matrix in zip(CAMERAS, matrices, strict=True):
        if frame > last_frame:
            break
        if frame:
            camera_op.Set(previous, frame - 1)
        camera_op.Set(matrix, frame)
        previous = matrix

    cache = UsdGeom.XformCache()
    xforms = []
    for path in body_paths:
        prim = replay.GetPrimAtPath(path)
        original = cache.GetLocalToWorldTransform(prim)
        scale = Gf.Matrix4d().SetScale(Gf.Transform(original).GetScale())
        xforms.append((prim, scale))

    for index, (prim, scale) in enumerate(xforms):
        body = UsdGeom.Xformable(prim)
        body.ClearXformOpOrder()
        op = body.AddTransformOp(opSuffix="newtonReplay")
        body.SetResetXformStack(True)
        UsdPhysics.RigidBodyAPI(prim).CreateRigidBodyEnabledAttr(False)
        for frame, poses in enumerate(motion):
            x, y, z, qx, qy, qz, qw = (float(value) for value in poses[index])
            rotation = Gf.Quatd(qw, Gf.Vec3d(qx, qy, qz)).GetNormalized()
            matrix = scale * Gf.Matrix4d().SetRotate(rotation).SetTranslateOnly(Gf.Vec3d(x, y, z))
            if frame == 0:
                op.Set(matrix)
            op.Set(matrix, frame)
    replay_path = destination / "tabletop_replay.usd"
    if not replay.Export(str(replay_path), addSourceFileComment=False):
        raise RuntimeError("Newton replay USD export failed")


def simulate(args, physics, body, hands):
    import numpy as np
    import torch

    from isaaclab.assets import ArticulationCfg, AssetBaseCfg
    from isaaclab.scene import InteractiveSceneCfg
    from isaaclab.sensors import ContactSensorCfg
    from isaaclab.sim import SimulationCfg, SimulationContext, UsdFileCfg
    from isaaclab.utils import instantiate
    from isaaclab_newton.physics import NewtonManager

    dt = 1 / PHYSICS_HZ
    steps_per_frame = PHYSICS_HZ // FPS
    total_steps = (args.frames - 1) * steps_per_frame
    command_names, initial_targets, positions = joint_commands(body, hands, total_steps)
    channel_limits = {channel["joint"]: channel["urdf_limits"] for group in hands.values() for channel in group}
    mimic = {item["joint"]: (channel["joint"], item["multiplier"], item["offset_rad"])
             for group in hands.values() for channel in group for item in channel["mimic"]}
    initial_positions = initial_targets | {name: initial_targets[leader] * multiplier + offset
                                           for name, (leader, multiplier, offset) in mimic.items()}

    sim = SimulationContext(SimulationCfg(
        physics=physics, device=args.device, dt=dt, render_interval=steps_per_frame, use_newton_actuators=False,
    ))
    config = InteractiveSceneCfg(num_envs=1, env_spacing=1.0)
    config.workcell = AssetBaseCfg(prim_path="{ENV_REGEX_NS}/Workcell", spawn=UsdFileCfg(usd_path=str(WORKCELL)))
    config.block_contact = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Workcell/Block")
    NewtonManager.request_extended_contact_attribute("force")
    config.robot = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=UsdFileCfg(usd_path=str(args.robot), variants={"Physics": "mujoco"}, fix_root_link=True),
        init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, PELVIS_HEIGHT), joint_pos=initial_positions),
        actuators={
            "body": group_actuator(body, 110.0, 2.5, 0.02),
            "hands": group_actuator(channel_limits, 2.0, 0.06, 0.001),
        },
    )
    scene = instantiate(config)
    sim.reset()
    scene.reset()
    model = NewtonManager.get_model()
    robot = scene["robot"]
    if sim.physics_manager.__name__ != "NewtonMJWarpManager" or not robot.is_fixed_base:
        raise RuntimeError("The demo requires Newton MJWarp and a fixed pelvis")
    if model.constraint_mimic_count != len(mimic) or set(robot.joint_names) != set(command_names) | set(mimic):
        raise RuntimeError("The loaded joint names or mimic constraints differ from the audited mapping")

    command_ids = torch.tensor([robot.joint_names.index(name) for name in command_names], device=args.device)
    positions = torch.as_tensor(positions, device=args.device).unsqueeze(1)
    robot.write_joint_position_to_sim_index(position=robot.data.default_joint_pos.torch.clone())
    robot.write_joint_velocity_to_sim_index(velocity=robot.data.default_joint_vel.torch.clone())
    sim.forward()
    block_body, = [label for label in model.body_label if label.endswith("/Workcell/Block")]
    block_id = model.body_label.index(block_body)
    shape_labels = model.shape_label
    block_shapes = set(model.body_shapes[block_id])
    step = 0
    motion = []
    measured_poses = []
    block_contact_frames = Counter()
    with (args.output / "trajectory.jsonl").open("x") as trace:
        for frame in range(args.frames):
            t = step / PHYSICS_HZ
            state = NewtonManager.get_state_0()
            body_poses = state.body_q.numpy()
            block_xyz = body_poses[block_id, :3]
            joint_pos = robot.data.joint_pos.torch[0].cpu().numpy().copy()
            joint_vel = robot.data.joint_vel.torch[0].cpu().numpy()
            if not all(np.isfinite(values).all() for values in (body_poses, joint_pos, joint_vel)):
                raise RuntimeError(f"Non-finite Newton state at step {step}")

            contacts = NewtonManager.get_contacts()
            contact_count = int(contacts.rigid_contact_count.numpy()[0])
            shape0 = contacts.rigid_contact_shape0.numpy()[:contact_count]
            shape1 = contacts.rigid_contact_shape1.numpy()[:contact_count]
            partners = {shape_labels[b] for a, b in zip(shape0, shape1, strict=True) if a in block_shapes and b >= 0}
            partners.update(shape_labels[a] for a, b in zip(shape0, shape1, strict=True) if b in block_shapes and a >= 0)
            block_contact_frames.update(partners)
            motion.append(body_poses)
            measured_poses.append(joint_pos)
            trace.write(json.dumps({"frame": frame, "physics_step": step, "time_s": t,
                                    "joint_pos_rad": joint_pos.tolist(), "joint_vel_rad_s": joint_vel.tolist(),
                                    "block_position_m": block_xyz.tolist(), "block_contacts": sorted(partners)}) + "\n")
            if frame % FPS == 0 or frame == args.frames - 1:
                print(f"[tabletop] t={t:.3f}s frame={frame + 1}/{args.frames} block={block_xyz.tolist()} "
                      f"contacts={sorted(path.split('/')[-1] for path in partners)}", flush=True)
            if frame + 1 < args.frames:
                for _ in range(steps_per_frame):
                    robot.actuators.target_command.set_position_index(value=positions[step], joint_ids=command_ids)
                    scene.write_data_to_sim()
                    sim.step(render=False)
                    scene.update(dt)
                    step += 1

    export_scene(sim.stage, args.output, model.body_label, motion)
    block_trajectory = np.asarray(motion)[:, block_id, :3]
    joint_ranges = np.ptp(measured_poses, axis=0).tolist()
    report = {
        "physics_manager": sim.physics_manager.__name__, "solver": type(physics.solver_cfg).__name__,
        "integrator": physics.solver_cfg.integrator, "device": str(model.device),
        "newton_version": version("newton"), "fixed_base": robot.is_fixed_base,
        "physics_hz": PHYSICS_HZ, "fps": FPS,
        "steps_completed": step, "samples": args.frames, "last_sample_s": step / PHYSICS_HZ,
        "commanded_joint_count": len(command_names), "mimic_count": model.constraint_mimic_count, "bodies": model.body_count,
        "joint_names": robot.joint_names, "joint_excursion_rad": dict(zip(robot.joint_names, joint_ranges, strict=True)),
        "block_initial_m": block_trajectory[0].tolist(), "block_final_m": block_trajectory[-1].tolist(),
        "block_max_xy_displacement_m": float(np.linalg.norm(block_trajectory[:, :2] - block_trajectory[0, :2], axis=1).max()),
        "block_contact_sample_counts": dict(block_contact_frames),
        "robot_entry_usd": str(args.robot.relative_to(ROOT) if args.robot.is_relative_to(ROOT) else args.robot),
    }
    for key, path in (("workcell", WORKCELL), ("scene", args.output / "tabletop_scene.usd"),
                      ("replay", args.output / "tabletop_replay.usd")):
        with path.open("rb") as source:
            report[f"{key}_sha256"] = hashlib.file_digest(source, "sha256").hexdigest()
    (args.output / "simulation.json").write_text(json.dumps(report, indent=2) + "\n")


def main():
    os.environ.setdefault("WARP_CACHE_PATH", str(ROOT / ".cache/warp"))
    from isaaclab.app import add_launcher_args, launch_simulation

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    parser.add_argument("--robot", type=Path, default=ROBOT, help="Audited Newton robot USD")
    parser.add_argument("--frames", type=int, default=FPS * 9)
    add_launcher_args(parser)
    args = parser.parse_args()
    if args.frames < 2:
        parser.error("provide at least two samples for replay")
    if not args.device or not args.device.startswith("cuda"):
        parser.error("the Isaac Lab MJWarp tabletop example requires CUDA")
    args.robot = args.robot.resolve(strict=True)
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg

    physics = NewtonCfg(use_cuda_graph=False, solver_cfg=MJWarpSolverCfg(nconmax=1024, integrator="implicitfast"))
    with launch_simulation(physics, args) as resolved_physics:
        simulate(args, resolved_physics, *read_mapping())


if __name__ == "__main__":
    main()
