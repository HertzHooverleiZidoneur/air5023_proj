"""Sample Stretch joint paths and guard arm motion with live MuJoCo contacts."""
from math import ceil

import mujoco
import numpy as np

from evaluation.success_checker import descendant_geoms
from manipulation.arm_controller import ARM_JOINTS, GRASP_CENTER, TELESCOPE_JOINTS, set_arm_qpos


class GraspFailure(Exception):
    def __init__(self, reason, stage, detail):
        super().__init__(detail)
        self.reason = reason
        self.stage = stage


class CheckedArm:
    def __init__(self, robot, target_body, *, position_tolerance, arrival_timeout, deadline=None):
        self.robot = robot
        self.model = robot.model
        self.scratch = mujoco.MjData(self.model)
        self.position_tolerance = position_tolerance
        self.arrival_timeout = arrival_timeout
        self.deadline = deadline
        self.limits = {joint: self.model.actuator(joint).ctrlrange for joint in ARM_JOINTS}
        self.linear_addresses = [self.model.joint(name).qposadr[0]
                                 for name in ("joint_lift", *TELESCOPE_JOINTS)]
        self.angular_addresses = [self.model.joint(f"joint_{name}").qposadr[0]
                                  for name in ARM_JOINTS[2:]]
        self.arm_geoms = set(descendant_geoms(self.model, "link_lift"))
        self.target_geoms = set(descendant_geoms(self.model, target_body))
        self.left_finger = set(descendant_geoms(self.model, "link_gripper_finger_left"))
        self.right_finger = set(descendant_geoms(self.model, "link_gripper_finger_right"))
        self.finger_geoms = self.left_finger | self.right_finger

    def current_targets(self):
        joints = self.robot.get_state()["joints"]
        return {name: float(np.clip(joints[name], *limits)) for name, limits in self.limits.items()}

    def _geom_label(self, geom_id):
        geom = self.model.geom(geom_id)
        body = self.model.body(int(geom.bodyid[0])).name
        return f"{body}/{geom.name or geom_id}"

    def _first_collision(self, data, allow_fingers):
        for contact in data.contact:
            first, second = contact.geom
            if contact.dist > 0 or not (first in self.arm_geoms or second in self.arm_geoms):
                continue
            if allow_fingers:
                touches_target = ((first in self.finger_geoms and second in self.target_geoms)
                                  or (second in self.finger_geoms and first in self.target_geoms))
                # The compliant pads can touch the other finger when closing empty.
                fingers_touch = ((first in self.left_finger and second in self.right_finger)
                                 or (second in self.left_finger and first in self.right_finger))
                if touches_target or fingers_touch:
                    continue
            return f"{self._geom_label(first)} touches {self._geom_label(second)}"
        return None

    def check_path(self, segments, *, allow_fingers=False):
        """Check consecutive joint segments in a snapshot of the current scene."""
        live = self.robot.data
        self.scratch.qpos[:] = live.qpos
        self.scratch.mocap_pos[:] = live.mocap_pos
        self.scratch.mocap_quat[:] = live.mocap_quat
        for stage, targets in segments:
            start = self.scratch.qpos.copy()
            set_arm_qpos(self.scratch, targets)
            delta = self.scratch.qpos - start
            linear = np.abs(delta[self.linear_addresses]).sum()
            angular = np.abs(delta[self.angular_addresses]).sum()
            samples = max(1, ceil(linear / 0.005), ceil(angular / 0.03))
            for sample in range(samples + 1):
                self.scratch.qpos[:] = start + (sample / samples) * delta
                mujoco.mj_fwdPosition(self.model, self.scratch)
                collision = self._first_collision(self.scratch, allow_fingers)
                if collision:
                    raise GraspFailure("path_collision", stage, f"Sample {sample}/{samples}: {collision}")

    def check_contacts(self, stage, *, allow_fingers=False):
        collision = self._first_collision(self.robot.data, allow_fingers)
        if collision:
            raise GraspFailure("execution_collision", stage, collision)

    def step(self, stage, *, allow_fingers=False):
        stop_time = self.robot.data.time + 1 / self.robot.control_hz
        if self.deadline is not None and stop_time > self.deadline + 1e-8:
            raise GraspFailure("grasp_timeout", stage, "The grasp state exhausted its simulation-time budget")
        self.robot.step()
        self.check_contacts(stage, allow_fingers=allow_fingers)

    def hold(self, stage, duration, *, allow_fingers=False):
        for _ in range(ceil(duration * self.robot.control_hz)):
            self.step(stage, allow_fingers=allow_fingers)

    def move(self, stage, targets, duration, *, retreat=None, position=None,
             settle=0, allow_fingers=False):
        # Real servo tracking can differ from the nominal plan. Recheck from the
        # measured state before sending the first command for this segment.
        self.check_path([(stage, targets)], allow_fingers=allow_fingers)
        current = self.current_targets()
        start = {name: current[name] for name in targets}
        if retreat is not None:
            retreat.append(start)
        steps = ceil(duration * self.robot.control_hz)
        for step in range(1, steps + 1):
            t = step / steps
            blend = 3 * t * t - 2 * t * t * t
            self.robot.set_joint_targets(**{name: (1 - blend) * start[name] + blend * target
                                            for name, target in targets.items()})
            self.step(stage, allow_fingers=allow_fingers)
        self.hold(stage, settle, allow_fingers=allow_fingers)
        self._wait_for_arrival(stage, targets, position, allow_fingers=allow_fingers)

    def _arrival_error(self, targets, position):
        if position is not None:
            actual = self.robot.data.body(GRASP_CENTER).xpos
            error = np.linalg.norm(actual - position)
            if error > self.position_tolerance:
                return f"TCP error {error:.3f} m exceeds {self.position_tolerance:.3f} m"
        else:
            joints = self.robot.get_state()["joints"]
            for name, target in targets.items():
                tolerance = 0.02 if name in ARM_JOINTS[:2] else 0.05
                error = abs(joints[name] - target)
                if error > tolerance:
                    return f"{name} error {error:.3f} exceeds joint tolerance {tolerance:.3f}"
        return None

    def _wait_for_arrival(self, stage, targets, position, *, allow_fingers):
        steps = ceil(self.arrival_timeout * self.robot.control_hz)
        for step in range(steps + 1):
            error = self._arrival_error(targets, position)
            if error is None:
                return
            if step < steps:
                self.step(stage, allow_fingers=allow_fingers)
        raise GraspFailure("arrival_timeout", stage, error)
