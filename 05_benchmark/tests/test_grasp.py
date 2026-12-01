from pathlib import Path

import mujoco
import numpy as np
import pytest

from configs import load
from evaluation.success_checker import SuccessChecker
from manipulation.grasp import grasp_cup
from robot.robot_interface import RobotInterface


SCENE = Path(__file__).resolve().parents[2] / "scenes/kitchen/generated/kitchen.xml"
TARGET = "red_cup_main"
pytestmark = pytest.mark.skipif(not SCENE.is_file(), reason="Build the RoboCasa kitchen first")


@pytest.fixture
def kitchen(request):
    cup_offset, blocked = request.param
    if blocked:
        spec = mujoco.MjSpec.from_file(str(SCENE))
        spec.worldbody.add_geom(name="grasp_obstacle", type=mujoco.mjtGeom.mjGEOM_BOX,
                                pos=[3.55, -1.80, 0.99], size=[0.11, 0.018, 0.06])
        model = spec.compile()
    else:
        model = mujoco.MjModel.from_xml_path(str(SCENE))
    # Vary the initial placement before simulation starts. The cup is free to
    # move under gravity and contact throughout the grasp.
    base = model.jnt_qposadr[model.body("base_link").jntadr[0]]
    model.qpos0[base:base + 2] = [3.525, -1.30]
    cup = model.joint("red_cup_joint0").qposadr[0]
    model.qpos0[cup:cup + 2] += cup_offset

    with RobotInterface(model=model, cameras=False) as robot:
        robot.set_gripper(open=True)
        robot.move_joints({"lift": 0.55, "arm": 0, "head_pan": -1.57, "head_tilt": -0.45}, 2.5)
        robot.hold(0.5)
        task = load("task")
        checker = SuccessChecker(robot, TARGET, task["minimum_lift_metres"], task["minimum_hold_seconds"])
        yield robot, checker


@pytest.mark.parametrize("kitchen", [((0, 0), False), ((0.025, 0), False), ((-0.035, 0.025), False)],
                         indirect=True, ids=["center", "forward", "near_rearward"])
def test_grasps_three_reachable_cup_positions(kitchen):
    robot, checker = kitchen
    result = grasp_cup(robot, TARGET, checker)
    assert result.metrics["success"], result.attempts
    assert result.metrics["lift_metres"] >= checker.lift_height
    assert result.metrics["held_seconds"] >= checker.hold_seconds
    assert result.metrics["left_contact"] and result.metrics["right_contact"]
    assert not result.metrics["environment_contact"]


@pytest.mark.parametrize("kitchen, reason", [(((2, 0), False), "unreachable"),
                                           (((0, 0), True), "path_collision")],
                         indirect=["kitchen"], ids=["unreachable", "blocked"])
def test_rejects_invalid_paths_before_any_motion(kitchen, reason):
    robot, checker = kitchen
    before = robot.data.qpos.copy(), robot.data.time, robot.command.to_dict()
    result = grasp_cup(robot, TARGET, checker)

    assert not result.metrics["success"]
    assert result.failure_reason == reason
    assert all(attempt["outcome"] == reason for attempt in result.attempts)
    if reason == "path_collision":
        assert all("grasp_obstacle" in attempt["detail"] for attempt in result.attempts)
    np.testing.assert_array_equal(robot.data.qpos, before[0])
    assert robot.data.time == before[1]
    assert robot.command.to_dict() == before[2]


@pytest.mark.parametrize("kitchen", [((0, 0), False)], indirect=True)
def test_recovers_after_missed_grip_and_tries_next_candidate(kitchen):
    robot, checker = kitchen
    config = load("grasp")
    centered = config["candidates"][0]
    miss = {**centered, "name": "short_approach", "grasp_offset_metres": [0, 0.085, 0]}
    config["candidates"] = [miss, centered]
    phases = []
    result = grasp_cup(robot, TARGET, checker, config=config, phase=phases.append)

    assert result.metrics["success"], result.attempts
    failed, succeeded = result.attempts
    assert failed["outcome"] == "no_grasp"
    assert failed["stage"] == "close"
    assert failed["recovery"]["outcome"] == "recovered"
    assert succeeded["outcome"] == "success"
    assert phases.count("close") == 2 and phases.count("lift") == 1


@pytest.mark.parametrize("kitchen", [((0, 0), False)], indirect=True)
def test_times_out_when_tcp_does_not_reach_goal(kitchen):
    robot, checker = kitchen
    config = load("grasp")
    config.update(arrival_tolerance_metres=0.001, arrival_timeout_seconds=0.1,
                  candidates=config["candidates"][:1])
    phases = []
    result = grasp_cup(robot, TARGET, checker, config=config, phase=phases.append)

    assert not result.metrics["success"]
    assert result.failure_reason == "arrival_timeout"
    assert result.attempts[0]["stage"] == "pregrasp"
    assert result.attempts[0]["recovery"]["outcome"] == "recovered"
    assert "close" not in phases


@pytest.mark.parametrize("kitchen", [((0, 0), False)], indirect=True)
def test_whole_grasp_stops_at_the_state_budget(kitchen):
    robot, checker = kitchen
    started = robot.data.time
    result = grasp_cup(robot, TARGET, checker, timeout=0.1)

    assert result.failure_reason == "grasp_timeout"
    assert not result.metrics["success"]
    assert len(result.attempts) == 1
    assert robot.data.time - started == pytest.approx(0.1)
