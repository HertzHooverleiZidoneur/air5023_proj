"""TEAM-02: implement this protocol in a local model or remote inference client."""
from typing import Protocol, Sequence
from perception.observation import Observation
from vla.action_adapter import Action


class PolicyInferenceError(RuntimeError):
    """A model backend was unavailable or could not perform inference."""


class Policy(Protocol):
    def reset(self, instruction: str) -> None: ...
    def predict(self, observation: Observation) -> Sequence[Action]: ...


def run_policy(robot, policy: Policy, instruction: str, max_steps=1200, *, on_step=None,
               step=None, fixed_base=False):
    """Run validated chunks until the tick budget or the on_step callback stops execution."""
    from vla.action_adapter import apply_action, validate_action
    advance = robot.step if step is None else step
    completed = 0
    try:
        policy.reset(instruction)
        while completed < max_steps:
            chunk = list(policy.predict(robot.get_observation(instruction)))
            if getattr(robot, "realtime", False):
                robot.resync_realtime()
            if not 1 <= len(chunk) <= robot.control_hz:
                raise ValueError("Policy chunk must contain 1..control_hz actions (<=1 s)")
            for action in chunk:
                validate_action(robot, action)
                if fixed_base and any(action.base_velocity):
                    raise ValueError("The docked grasp policy must keep the base stationary")
            for action in chunk:
                apply_action(robot, action)
                advance()
                completed += 1
                if on_step is not None and on_step():
                    return
                if completed >= max_steps:
                    break
    finally:
        robot.move_base(0, 0)
        robot.server.push_command(robot.command)
