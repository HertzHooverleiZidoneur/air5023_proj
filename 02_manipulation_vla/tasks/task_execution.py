"""Finite-state execution for the fixed red-cup task."""
from collections import Counter
from dataclasses import dataclass
from math import ceil, floor, isfinite

import numpy as np

from evaluation.success_checker import SuccessChecker
from manipulation.checked_arm import GraspFailure
from manipulation.grasp import grasp_cup
from navigation.navigation_interface import navigate
from navigation.grid_navigation import NavigationBlocked, NavigationUnreachable, GridNavigationError
from tasks.target_locator import locate_red_cup
from vla.policy_interface import PolicyInferenceError, run_policy


@dataclass(frozen=True)
class Transition:
    next_state: str
    reason: str | None = None
    detail: str | None = None


class RedCupExecution:
    def __init__(self, robot, metadata, instruction, strategy, task_config, settings, *,
                 policy, target_provider, phase, record, navigation_session=None, goal_pose=None):
        if (navigation_session is None) != (goal_pose is None):
            raise ValueError("Supply both a navigation session and a goal pose")
        self.navigation_session = navigation_session
        self.goal_pose = goal_pose
        self.arrival = None
        for name in ("navigation_attempts", "perception_attempts"):
            if type(settings[name]) is not int or settings[name] < 1:
                raise ValueError(f"{name} must be a positive integer")
        budgets = ["navigation_timeout_seconds", "perception_timeout_seconds",
                   "grasp_timeout_seconds", "policy_timeout_seconds"]
        if strategy == "hybrid":
            budgets.append("hybrid_policy_timeout_seconds")
        for name in budgets:
            if not isfinite(settings[name]) or settings[name] <= 0:
                raise ValueError(f"{name} must be finite and positive")

        self.robot = robot
        self.instruction = instruction
        self.strategy = strategy
        self.target_body = metadata["target_body"]
        self.waypoints = metadata["navigation_waypoints"] if navigation_session is None else ()
        self.task_config = task_config
        self.settings = settings
        self.policy = policy
        self.target_provider = target_provider
        self.phase = phase
        self.record = record
        self.state_attempts = Counter()
        self.state_trace = []
        self.grasp_attempts = []
        self.success_trace = []
        self.policy_ticks = 0
        self.target_position = None

    def run(self):
        handlers = {"initialize": self._initialize, "navigate": self._navigate,
                    "perceive": self._perceive, "grasp": self._grasp,
                    "policy": self._policy, "verify": self._verify}
        state = "initialize"
        while state in handlers:
            started = float(self.robot.data.time)
            self.state_attempts[state] += 1
            transition = handlers[state]()
            self.state_trace.append({"state": state, "next_state": transition.next_state,
                                     "attempt": self.state_attempts[state], "entered_at": started,
                                     "exited_at": float(self.robot.data.time),
                                     "reason": transition.reason, "detail": transition.detail})
            state = transition.next_state

        terminal = self.state_trace[-1]
        success = state == "finished"
        return {**self.checker.update(), "success": success, "strategy": self.strategy,
                **({"navigation_arrival": self.arrival} if self.arrival else {}),
                "grasp_attempts": self.grasp_attempts,
                "failure_stage": None if success else terminal["state"],
                "failure_reason": terminal["reason"], "failure_detail": terminal["detail"]}

    def _record(self, stage):
        self.record(stage, self.checker)

    def _initialize(self):
        self.phase("initialize")
        self.robot.set_gripper(open=True)
        self.robot.move_joints({"lift": 0.55, "arm": 0.0, "wrist_yaw": 0.0,
                                "wrist_pitch": 0.0, "wrist_roll": 0.0,
                                "head_pan": -1.57, "head_tilt": -0.45}, 2.5)
        self.robot.hold(0.5)
        self.checker = SuccessChecker(self.robot, self.target_body, self.task_config["minimum_lift_metres"],
                                      self.task_config["minimum_hold_seconds"])
        self._record("start")
        return Transition("navigate")

    def _navigate(self):
        self.phase("navigate")
        try:
            timeout = self.settings["navigation_timeout_seconds"]
            if self.navigation_session is None:
                navigate(self.robot, self.waypoints, timeout=timeout)
            else:
                visit = self.navigation_session.go(self.goal_pose, timeout=timeout)
                if visit is None:
                    return Transition("failed", "navigation_cancelled")
                self.arrival = {"goal": [visit.goal.x, visit.goal.y, visit.goal.yaw],
                                "estimated_pose": [visit.pose.x, visit.pose.y, visit.pose.yaw]}
        except NavigationBlocked as error:
            return Transition("failed", "navigation_blocked", str(error))
        except NavigationUnreachable as error:
            return Transition("failed", "navigation_unreachable", str(error))
        except GridNavigationError as error:
            return Transition("failed", "navigation_error", str(error))
        except TimeoutError as error:
            retry = self.state_attempts["navigate"] < self.settings["navigation_attempts"]
            return Transition("navigate" if retry else "failed", "navigation_timeout", str(error))
        except ValueError as error:
            return Transition("failed", "invalid_navigation_goal", str(error))
        self._record("navigated")
        return Transition({"scripted": "grasp", "visual": "perceive", "vla": "policy",
                           "hybrid": "perceive"}[self.strategy])

    def _read_target(self):
        observation = self.robot.get_observation(self.instruction)
        if self.target_provider is None:
            return locate_red_cup(self.robot, observation, self.settings["visual_cup_center_height_metres"])
        try:
            target = self.target_provider(observation)
            position = None if target is None else np.asarray(target, dtype=float)
        except (TypeError, ValueError, TimeoutError):
            return None
        if position is None or position.shape != (3,) or not np.isfinite(position).all():
            return None
        return position

    def _perceive(self):
        attempts = self.state_attempts["perceive"]
        if attempts == 1:
            self.perception_deadline = self.robot.data.time + self.settings["perception_timeout_seconds"]
        self.target_position = self._read_target()
        if self.target_position is not None:
            return Transition("grasp")

        steps = ceil(self.robot.control_hz / self.robot.camera_hz)
        next_sample = self.robot.data.time + steps / self.robot.control_hz
        if attempts >= self.settings["perception_attempts"] or next_sample > self.perception_deadline + 1e-8:
            return Transition("failed", "target_unavailable", "No valid cup position in the observation budget")
        self.robot.step(steps)
        return Transition("perceive", "target_unavailable")

    def _visual_grasp_goal(self):
        # Re-observe after a failed attempt using the latest camera image.
        if self.target_position is None:
            return self._read_target()
        goal, self.target_position = self.target_position, None
        return goal

    def _grasp(self):
        locate = self._visual_grasp_goal if self.strategy in {"visual", "hybrid"} else None
        close = self._close_with_policy if self.strategy == "hybrid" else None
        grasp = grasp_cup(self.robot, self.target_body, self.checker, locate_target=locate,
                          timeout=self.settings["grasp_timeout_seconds"], phase=self.phase, record=self._record,
                          close_with_policy=close)
        self.success_trace, self.grasp_attempts = grasp.trace, grasp.attempts
        if grasp.metrics["success"]:
            return Transition("verify")
        return Transition("failed", grasp.failure_reason, grasp.attempts[-1].get("detail"))

    def _run_policy(self, seconds, evaluate_step, *, arm=None):
        stage = "policy" if arm is None else "policy_close"
        self.phase(stage)
        steps = floor(seconds * self.robot.control_hz + 1e-8)
        advance = None if arm is None else lambda: arm.step(stage, allow_fingers=True)

        def on_step():
            self.policy_ticks += 1
            return evaluate_step()

        try:
            run_policy(self.robot, self.policy, self.instruction, max_steps=steps,
                       on_step=on_step, step=advance, fixed_base=arm is not None)
        except TimeoutError as error:
            raise GraspFailure("policy_inference_timeout", stage, str(error)) from error
        except PolicyInferenceError as error:
            raise GraspFailure("policy_inference_error", stage, str(error)) from error
        except (TypeError, ValueError) as error:
            raise GraspFailure("policy_action_error", stage, str(error)) from error

    def _close_with_policy(self, arm, checker):
        contact_since = None
        contact_seconds = 0.2

        def evaluate_step():
            nonlocal contact_since
            metrics = checker.update()
            if not (metrics["left_contact"] and metrics["right_contact"]):
                contact_since = None
                return False
            moment = metrics["simulation_time"]
            if contact_since is None:
                contact_since = moment
            return moment - contact_since >= contact_seconds - 1e-8

        self._run_policy(self.settings["hybrid_policy_timeout_seconds"], evaluate_step, arm=arm)
        if contact_since is None or self.robot.data.time - contact_since < contact_seconds - 1e-8:
            raise GraspFailure("no_grasp", "policy_close", "The policy did not establish continuous bilateral contact")

    def _policy(self):
        def evaluate_step():
            metrics = self.checker.update()
            self.success_trace.append(metrics)
            return metrics["success"]

        try:
            self._run_policy(self.settings["policy_timeout_seconds"], evaluate_step)
        except GraspFailure as error:
            return Transition("failed", error.reason, str(error))
        if not self.success_trace or not self.success_trace[-1]["success"]:
            return Transition("failed", "policy_budget_exhausted", "The policy did not complete the physical grasp")
        return Transition("verify")

    def _verify(self):
        if self.checker.update()["success"]:
            return Transition("finished")
        return Transition("failed", "hold_failed", "The simulated grasp did not satisfy the task criteria")
