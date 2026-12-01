import base64

import numpy as np
import pytest

from perception.observation import Observation
from robot.robot_interface import RobotInterface
from vla.action_adapter import apply_action
from vla.octo_contract import ACTION_SHAPE, CHECKPOINT_ID, DATASET, IMAGE_SHAPE
from vla.octo_policy import OctoPolicy
from vla.policy_interface import PolicyInferenceError


@pytest.fixture
def octo(monkeypatch, request):
    policy = OctoPolicy("http://127.0.0.1:8765", control_hz=20, seed=getattr(request, "param", 0))
    bounds = [0.024, 0, 0.024, 0, 0, 0, 1.0]
    health = {"checkpoint_id": CHECKPOINT_ID, "dataset": DATASET,
              "action_min": [-value for value in bounds[:-1]] + [0.0], "action_max": bounds}
    model_actions = np.zeros(ACTION_SHAPE)
    requests = []

    def fake_request(path, payload=None):
        if path == "/health":
            return health
        requests.append(payload)
        return {"actions": model_actions}

    monkeypatch.setattr(policy, "_request", fake_request)
    policy.reset("Navigate to the table and pick up the red cup.")
    return policy, model_actions, requests, health


def observation(time=0.0, value=0, arm=0.21, lift=0.60):
    return Observation("pick up the red cup", {"joints": {"arm": arm, "lift": lift}},
                       {"head": np.full((12, 8, 3), value, dtype=np.uint8)}, time)


def test_one_octo_lift_delta_moves_only_the_lift(octo):
    policy, model_actions, _, _ = octo
    model_actions[0, [2, 6]] = [0.020, 1.0]
    with RobotInterface(cameras=False) as robot:
        robot.set_joint_targets(lift=0.6, arm=0.2)
        robot.set_gripper(open=True)
        robot.hold(2)
        before = robot.get_state()["joints"]
        command = policy.predict(observation(arm=before["arm"], lift=before["lift"]))
        assert len(command) == 4
        for action in command:
            assert action.base_velocity == (0, 0)
            assert action.gripper == 1
            assert action.joint_targets == {"lift": pytest.approx(before["lift"] + 0.020)}
            apply_action(robot, action)
            robot.step()
        robot.hold(1)
        after = robot.get_state()["joints"]
        assert after["lift"] > before["lift"] + 0.005
        assert after["arm"] == pytest.approx(before["arm"], abs=0.005)


def test_history_and_action_limit_clipping(octo):
    policy, actions, requests, _ = octo
    actions[0, [0, 2]] = [0.015, -0.012]
    first = policy.predict(observation(value=15, arm=0.517, lift=0.01))[0]
    second = policy.predict(observation(time=0.2, value=70, arm=0.518, lift=0.001))[0]
    assert first.joint_targets == second.joint_targets == {"arm": 0.52, "lift": 0}
    assert second.gripper == 0
    assert [request["timestep_pad_mask"] for request in requests] == [[False, True], [True, True]]
    assert [request["seed"] for request in requests] == [0, 1]
    assert requests[1]["instruction"] == "pick up the red cup."
    frames = np.frombuffer(base64.b64decode(requests[1]["frames_rgb"]), dtype=np.uint8).reshape(IMAGE_SHAPE)
    assert frames[0].min() == frames[0].max() == 15
    assert frames[1].min() == frames[1].max() == 70


@pytest.mark.parametrize("octo", [2**32 - 1], indirect=True)
def test_prediction_seeds_advance_within_episode_and_restart_on_reset(octo):
    policy, _, requests, _ = octo
    policy.predict(observation())
    policy.predict(observation(time=0.2))
    policy.reset("pick up the red cup")
    policy.predict(observation())

    assert [request["seed"] for request in requests] == [2**32 - 1, 0, 2**32 - 1]


@pytest.mark.parametrize("column, value, reason", [(6, np.nan, "finite"), (1, 0.002, "lateral")])
def test_invalid_unused_prediction_step_is_rejected(octo, column, value, reason):
    policy, actions, requests, _ = octo
    actions[3, column] = value
    with pytest.raises(ValueError, match=reason):
        policy.predict(observation())
    actions[3, column] = 0
    policy.predict(observation())
    assert [request["seed"] for request in requests] == [0, 0]


def test_checkpoint_identifier_set_only_after_valid_handshake(octo):
    policy, _, _, health = octo
    assert policy.checkpoint_id == CHECKPOINT_ID
    health["checkpoint_id"] = "other"
    with pytest.raises(PolicyInferenceError, match="different checkpoint"):
        policy.reset("pick up the red cup")
    assert policy.checkpoint_id is None
