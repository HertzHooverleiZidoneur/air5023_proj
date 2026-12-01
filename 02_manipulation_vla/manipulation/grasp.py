"""Generate and execute a bounded sequence of cup grasps at a fixed base pose."""
from dataclasses import dataclass
from math import ceil

import numpy as np
from scipy.spatial.transform import Rotation

from configs import load
from manipulation.arm_controller import UnreachablePoseError, solve_ik
from manipulation.checked_arm import CheckedArm, GraspFailure


@dataclass
class GraspResult:
    metrics: dict
    trace: list
    attempts: list
    failure_reason: str | None = None


def _offset(values):
    vector = np.asarray(values, dtype=float)
    if vector.shape != (3,) or not np.isfinite(vector).all():
        raise ValueError("Grasp offsets must be finite XYZ vectors in metres")
    return vector


def _plan(arm, grasp, pregrasp, clearance):
    prepare = {"lift": float(np.clip(grasp[2] - clearance, *arm.limits["lift"]))}
    stage = "pregrasp"
    try:
        seed = {**arm.current_targets(), **prepare}
        pregrasp_joints = solve_ik(arm.robot, {"position": pregrasp}, seed=seed)
        stage = "approach"
        grasp_joints = solve_ik(arm.robot, {"position": grasp}, seed=pregrasp_joints)
    except UnreachablePoseError as error:
        raise GraspFailure("unreachable", stage, str(error)) from error

    arm.check_path([("pregrasp", prepare), ("pregrasp", pregrasp_joints), ("approach", grasp_joints)])
    return prepare, pregrasp_joints, grasp_joints


def _execute(arm, checker, grasp, pregrasp, config, retreat, trace, phase, record, close_with_policy):
    prepare, pregrasp_joints, grasp_joints = _plan(arm, grasp, pregrasp, config["prelift_clearance_metres"])
    phase("pregrasp")
    arm.move("pregrasp", prepare, 2.5, retreat=retreat)
    arm.move("pregrasp", pregrasp_joints, 2.5, retreat=retreat, position=pregrasp, settle=0.5)
    record("pregrasp")

    phase("approach")
    arm.move("approach", grasp_joints, 3, retreat=retreat, position=grasp, settle=0.8)
    record("approached")

    if close_with_policy is not None:
        close_with_policy(arm, checker)
        arm.robot.set_joint_targets(**arm.current_targets())
    phase("close")
    arm.robot.set_gripper(open=False)
    arm.hold("close", 1.5, allow_fingers=True)
    metrics = checker.update()
    record("closed")
    if not (metrics["left_contact"] and metrics["right_contact"]):
        raise GraspFailure("no_grasp", "close", "Both fingers must contact the cup before lifting")

    phase("lift")
    height = arm.current_targets()["lift"] + config["lift_distance_metres"]
    lift = min(height, float(arm.limits["lift"][1]))
    arm.move("lift", {"lift": lift}, 3, retreat=retreat, allow_fingers=True)
    metrics = checker.update()
    record("lifted")
    if not (metrics["left_contact"] and metrics["right_contact"]):
        raise GraspFailure("grip_lost", "lift", "Bilateral finger contact was lost during lifting")

    phase("verify")
    duration = max(2, checker.hold_seconds)
    for _ in range(ceil(duration * arm.robot.control_hz)):
        arm.step("verify", allow_fingers=True)
        trace.append(checker.update())
    metrics = trace[-1]
    if not metrics["success"]:
        raise GraspFailure("hold_failed", "verify", "The cup did not meet the lift and hold criteria")
    return metrics


def _recover(arm, retreat):
    arm.check_contacts("recover", allow_fingers=True)
    arm.robot.set_joint_targets(**arm.current_targets())
    arm.robot.set_gripper(open=True)
    arm.hold("recover", 1, allow_fingers=True)
    if _gripper_aperture(arm.robot) < 0.90:
        raise GraspFailure("gripper_open_timeout", "recover", "The gripper did not reopen for retreat")
    for targets in reversed(retreat):
        arm.move("recover", targets, 2.5)
    arm.hold("recover", 0.5)


def _gripper_aperture(robot):
    raw = robot.get_state()["joints"]["gripper"]
    return float(np.clip((raw + 0.376) / 0.936, 0, 1))


def _stop(arm):
    arm.robot.set_joint_targets(**arm.current_targets())
    arm.robot.set_gripper(position=_gripper_aperture(arm.robot))


def grasp_cup(robot, target_body, checker, *, config=None, locate_target=None, timeout=None,
              phase=lambda _: None, record=lambda _: None, close_with_policy=None):
    """Grasp with the base docked and gripper open, trying candidates in order."""
    config = load("grasp") if config is None else config
    for key in ("pregrasp_distance_metres", "prelift_clearance_metres", "lift_distance_metres",
                "arrival_tolerance_metres", "arrival_timeout_seconds"):
        if not np.isfinite(config[key]) or config[key] <= 0:
            raise ValueError(f"{key} must be finite and positive")
    cup_offset = _offset(config["cup_offset_metres"])
    candidates = [(entry["name"], _offset(entry["grasp_offset_metres"]), _offset(entry["pregrasp_offset_metres"]))
                  for entry in config["candidates"]]
    if not candidates:
        raise ValueError("At least one grasp candidate is required")

    arm = CheckedArm(robot, target_body, position_tolerance=config["arrival_tolerance_metres"],
                     arrival_timeout=config["arrival_timeout_seconds"],
                     deadline=None if timeout is None else float(robot.data.time) + timeout)
    attempts = []
    for name, grasp_offset, pregrasp_offset in candidates:
        cup = robot.get_object_pose(target_body)["position"] if locate_target is None else locate_target()
        if cup is None:
            attempts.append({"candidate": name, "outcome": "target_unavailable", "stage": "perceive"})
            return GraspResult({**checker.update(), "success": False}, [], attempts, "target_unavailable")
        yaw = robot.get_state()["base_pose"][2]
        rotation = Rotation.from_euler("z", yaw)
        grasp = cup + rotation.apply(cup_offset + grasp_offset)
        pregrasp = grasp + rotation.apply(pregrasp_offset + [0, config["pregrasp_distance_metres"], 0])
        attempt = {"candidate": name, "grasp_position": grasp.tolist(), "pregrasp_position": pregrasp.tolist()}
        attempts.append(attempt)
        retreat, trace = [], []
        try:
            metrics = _execute(arm, checker, grasp, pregrasp, config, retreat, trace, phase, record, close_with_policy)
        except GraspFailure as error:
            attempt.update(outcome=error.reason, stage=error.stage, detail=str(error),
                           metrics=checker.update())
            if error.reason == "grasp_timeout" or error.reason.startswith("policy_"):
                _stop(arm)
                return GraspResult({**checker.update(), "success": False}, trace, attempts, error.reason)
            if retreat:
                try:
                    _recover(arm, retreat)
                except GraspFailure as recovery_error:
                    _stop(arm)
                    attempt["recovery"] = {"outcome": recovery_error.reason, "detail": str(recovery_error)}
                    reason = "grasp_timeout" if recovery_error.reason == "grasp_timeout" else "recovery_blocked"
                    return GraspResult({**checker.update(), "success": False}, trace, attempts, reason)
                attempt["recovery"] = {"outcome": "recovered"}
                record("recovered")
        else:
            attempt.update(outcome="success", stage="verify")
            return GraspResult(metrics, trace, attempts)

    return GraspResult({**checker.update(), "success": False}, trace, attempts, attempts[-1]["outcome"])
