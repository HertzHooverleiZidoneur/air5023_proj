from types import SimpleNamespace

import numpy as np
import pytest

from configs import load
from perception.observation import Observation
from tasks import task_execution
from vla.action_adapter import Action


class RobotStub:
    control_hz = 20
    camera_hz = 10
    base_limits = (0.3, 1.0)

    def __init__(self):
        self.data = SimpleNamespace(time=0.0)
        self.base_velocity = (0, 0)
        self.velocities_applied = []
        self.command = object()
        self.server = SimpleNamespace(push_command=lambda _: None)

    def set_joint_targets(self, **targets):
        pass

    def set_gripper(self, **kwargs):
        pass

    def move_joints(self, targets, duration):
        self.hold(duration)

    def move_base(self, v, w):
        self.base_velocity = (v, w)

    def step(self, steps=1):
        self.velocities_applied.extend([self.base_velocity] * steps)
        self.data.time += steps / self.control_hz

    def hold(self, seconds):
        self.step(round(seconds * self.control_hz))

    def get_state(self):
        return {"base_pose": np.zeros(3)}

    def get_observation(self, instruction):
        return Observation(instruction, self.get_state(), {}, self.data.time)


@pytest.fixture
def make_task(monkeypatch):
    def create(strategy, *, waypoints=(), policy=None, target_provider=None, passed_at=float("inf"), **overrides):
        robot = RobotStub()
        monkeypatch.setattr(task_execution, "SuccessChecker", lambda *args: SimpleNamespace(
            update=lambda: {"success": robot.data.time >= passed_at - 1e-8}))
        return task_execution.RedCupExecution(
            robot, {"target_body": "red_cup_main", "navigation_waypoints": waypoints}, "pick up the red cup",
            strategy, load("task"), {**load("task_execution"), **overrides},
            policy=policy, target_provider=target_provider, phase=lambda _: None, record=lambda *args: None,
        )
    return create


def test_navigation_timeout_is_retried_then_reported(make_task):
    task = make_task("scripted", waypoints=[[1, 0, 0]], navigation_attempts=2, navigation_timeout_seconds=0.1)
    result = task.run()

    assert not result["success"]
    assert result["failure_reason"] == "navigation_timeout"
    assert task.robot.base_velocity == (0, 0)
    assert [(event["state"], event["next_state"]) for event in task.state_trace] == [
        ("initialize", "navigate"), ("navigate", "navigate"), ("navigate", "failed")]


def test_missing_vision_target_has_bounded_retries(make_task):
    image_times = []

    def no_target(observation):
        image_times.append(observation.image_time)
        return None

    task = make_task("visual", target_provider=no_target, perception_attempts=3)
    result = task.run()

    assert not result["success"]
    assert result["failure_reason"] == "target_unavailable"
    assert not task.grasp_attempts
    assert len(image_times) == 3
    assert np.diff(image_times) == pytest.approx([0.1, 0.1])


@pytest.mark.parametrize("second_action, passed_at, expected", [
    (Action(base_velocity=(0.1, 0)), 3.4, None),
    (Action(gripper=-1), float("inf"), "policy_action_error"),
    (Action(base_velocity=(0.1, 0)), float("inf"), "policy_budget_exhausted"),
])
def test_policy_chunks_use_the_physical_result_and_stop(make_task, second_action, passed_at, expected):
    policy = SimpleNamespace(reset=lambda _: None,
                             predict=lambda _: [Action(base_velocity=(0.1, 0)), second_action, Action()])
    task = make_task("vla", policy=policy, passed_at=passed_at, policy_timeout_seconds=0.15)
    result = task.run()

    assert result["success"] == (expected is None)
    assert result["failure_reason"] == expected
    assert task.robot.base_velocity == (0, 0)
    if expected == "policy_action_error":
        assert not task.success_trace
        assert (0.1, 0) not in task.robot.velocities_applied
    else:
        assert len(task.success_trace) == (2 if expected is None else 3)


def test_hybrid_waits_for_continuous_bilateral_contact(make_task):
    policy = SimpleNamespace(reset=lambda _: None, predict=lambda _: [Action(gripper=0)] * 4)
    task = make_task("hybrid", policy=policy)
    contact = iter([True, True, False, True, True, True, True, True])

    def step(stage, *, allow_fingers):
        assert stage == "policy_close" and allow_fingers
        task.robot.step()

    def sample():
        touching = next(contact)
        return {"left_contact": touching, "right_contact": touching, "simulation_time": task.robot.data.time}

    task._close_with_policy(SimpleNamespace(step=step), SimpleNamespace(update=sample))

    assert task.policy_ticks == 8
    assert task.robot.data.time == pytest.approx(0.4)


def test_hybrid_rejects_a_chunk_with_base_motion_before_stepping(make_task):
    policy = SimpleNamespace(reset=lambda _: None,
                             predict=lambda _: [Action(gripper=0), Action(base_velocity=(0.1, 0))])
    task = make_task("hybrid", policy=policy)
    arm = SimpleNamespace(step=lambda *args, **kwargs: pytest.fail("Invalid chunk must not advance the arm"))

    with pytest.raises(task_execution.GraspFailure, match="base stationary") as error:
        task._close_with_policy(arm, None)

    assert error.value.reason == "policy_action_error"
    assert task.policy_ticks == 0
    assert task.robot.base_velocity == (0, 0)
