"""A stationary policy for checking the task's action loop and failure budget."""
from vla.action_adapter import Action


class HoldPositionPolicy:
    def reset(self, instruction):
        pass

    def predict(self, observation):
        return [Action()]
