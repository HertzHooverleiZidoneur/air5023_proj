"""Run the red-cup task and export its stage snapshots and evaluation results."""
from collections import Counter
import json
from pathlib import Path

import numpy as np
from PIL import Image

from configs import load
from manipulation.arm_controller import GRASP_CENTER
from perception.red_cup import detect_red
from tasks.task_execution import RedCupExecution

INSTRUCTION = "Navigate to the table and pick up the red cup."
CONTROLLERS = {"scripted": "scripted_oracle_baseline", "visual": "visual_red_cup",
               "vla": "vla_policy", "hybrid": "hybrid_red_cup"}


def run(robot, metadata, output, instruction=INSTRUCTION, *, on_phase=None, strategy="scripted",
        policy=None, target_provider=None, execution_config=None, record_target_truth=True,
        navigation_session=None, goal_pose=None):
    if instruction.strip().lower().rstrip(".!。") != INSTRUCTION.lower().rstrip("."):
        raise ValueError("The red-cup task requires the documented instruction")
    if strategy not in CONTROLLERS:
        raise ValueError(f"Unknown task strategy: {strategy}")
    if strategy != "scripted" and not robot.camera_manager:
        raise ValueError(f"The {strategy} strategy requires robot cameras")
    uses_policy = strategy in {"vla", "hybrid"}
    if uses_policy:
        if not callable(getattr(policy, "reset", None)) or not callable(getattr(policy, "predict", None)):
            raise ValueError(f"The {strategy} strategy requires a Policy with reset and predict")
    if target_provider is not None and not callable(target_provider):
        raise ValueError("The visual target provider must be callable")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    stages = []
    stage_counts = Counter()

    def phase(name):
        if on_phase is not None:
            on_phase(name, float(robot.data.time))

    def record(stage, checker):
        stage_counts[stage] += 1
        count = stage_counts[stage]
        prefix = stage if count == 1 else f"{stage}_{count}"
        state = robot.get_state()
        target = (robot.get_object_pose(metadata["target_body"])["position"].tolist()
                  if record_target_truth else None)
        item = {"stage": stage, "artifact_prefix": prefix, "time": float(robot.data.time),
                "base_pose": state["base_pose"].tolist(), "joints": state["joints"],
                "target": target, "tcp": robot.data.body(GRASP_CENTER).xpos.tolist(),
                "grasp": checker.update()}
        if robot.camera_manager:
            image = robot.get_camera_image("head")
            item["red_detection"] = detect_red(image)
            for name in ("head", "wrist"):
                Image.fromarray(robot.get_camera_image(name)).save(output / f"{prefix}_{name}.png")
            from perception.camera import save_overview
            save_overview(robot, output / f"{prefix}_overview.png")
        stages.append(item)
        np.savez_compressed(output / f"{prefix}_state.npz", qpos=robot.data.qpos,
                            qvel=robot.data.qvel, ctrl=robot.data.ctrl, time=robot.data.time)
        print(json.dumps(item), flush=True)
        (output / "stages.json").write_text(json.dumps(stages, indent=2) + "\n")

    settings = load("task_execution") if execution_config is None else execution_config
    task = RedCupExecution(robot, metadata, instruction, strategy, load("task"), settings,
                           policy=policy, target_provider=target_provider, phase=phase, record=record,
                           navigation_session=navigation_session, goal_pose=goal_pose)
    result = task.run()
    checkpoint = getattr(policy, "checkpoint_id", None) if uses_policy else None
    result.update(controller=CONTROLLERS[strategy], vla_loaded=checkpoint is not None,
                  instruction=instruction, seed=metadata["seed"], physics_hz=1 / robot.model.opt.timestep,
                  control_hz=robot.control_hz, camera_hz=robot.camera_hz)
    if uses_policy:
        result.update(policy=type(policy).__name__, checkpoint=None if checkpoint is None else str(checkpoint),
                      policy_ticks=task.policy_ticks)
    (output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    (output / "success_trace.json").write_text(json.dumps(task.success_trace, indent=2) + "\n")
    (output / "state_trace.json").write_text(json.dumps(task.state_trace, indent=2) + "\n")
    record("finished", task.checker)
    return result
