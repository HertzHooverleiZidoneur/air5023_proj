"""Use Octo's CMU Stretch actions in the fixed-base manipulation stage."""
import base64
import json
import os
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

import numpy as np
from PIL import Image

from configs import load
from vla.action_adapter import Action
from vla.octo_contract import ACTION_SHAPE, CHECKPOINT_ID, DATASET, IMAGE_SHAPE, MODEL_HZ, SERVER_PORT
from vla.policy_interface import PolicyInferenceError


_AXES = (0, 2)  # CMU ee x is extension, ee z is lift, both in metres
_JOINTS = ("arm", "lift")
_JOINT_MAX = np.array([0.52, 1.10])  # pinned Stretch model's actuator limits
_NAVIGATION_PREFIX = "navigate to the table and "


class OctoPolicy:
    def __init__(self, url, control_hz, timeout=90, *, seed=0):
        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ValueError("Octo URL must be an HTTP(S) service URL")
        if not np.isfinite(timeout) or timeout <= 0:
            raise ValueError("Octo request timeout must be finite and positive")
        if not np.isfinite(control_hz) or control_hz < MODEL_HZ or control_hz % MODEL_HZ:
            raise ValueError(f"Octo requires a control rate that is a positive multiple of {MODEL_HZ} Hz")
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError("Octo seed must be a 32-bit unsigned integer")
        self.url = url.rstrip("/")
        self.timeout = timeout
        self.seed = seed
        self.ticks_per_action = int(control_hz / MODEL_HZ)
        self.checkpoint_id = None

    def _request(self, path, payload=None):
        request = Request(self.url + path)
        if payload is not None:
            request.add_header("Content-Type", "application/json")
            request.data = json.dumps(payload).encode()
        try:
            with urlopen(request, timeout=self.timeout) as response:
                reply = json.load(response)
        except HTTPError as error:
            raise PolicyInferenceError(f"Octo {path} returned HTTP {error.code}. See the server log.") from error
        except URLError as error:
            if isinstance(error.reason, TimeoutError):
                raise TimeoutError(f"Octo {path} timed out after {self.timeout:g} s") from error
            raise PolicyInferenceError(f"Could not connect to Octo at {self.url}: {error.reason}") from error
        except TimeoutError as error:
            raise TimeoutError(f"Octo {path} timed out after {self.timeout:g} s") from error
        except (OSError, ValueError) as error:
            raise PolicyInferenceError(f"Invalid response from Octo {path}: {error}") from error
        if not isinstance(reply, dict):
            raise PolicyInferenceError(f"Octo {path} must return a JSON object")
        return reply

    def reset(self, instruction):
        self.checkpoint_id = None
        prompt = instruction.strip()
        if prompt.casefold().startswith(_NAVIGATION_PREFIX):
            prompt = prompt[len(_NAVIGATION_PREFIX):].strip()
        if not prompt:
            raise ValueError("Octo requires a manipulation instruction")
        health = self._request("/health")
        if health.get("checkpoint_id") != CHECKPOINT_ID or health.get("dataset") != DATASET:
            raise PolicyInferenceError("Octo server has a different checkpoint or action dataset")
        limits = np.asarray([health.get("action_min"), health.get("action_max")], dtype=float)
        if limits.shape != (2, ACTION_SHAPE[1]) or not np.isfinite(limits).all() or np.any(limits[0] > limits[1]):
            raise PolicyInferenceError("Octo server did not provide valid CMU Stretch action ranges")
        self._action_min, self._action_max = limits[:, _AXES]
        self._prompt = prompt
        self._previous_image = None
        self._previous_time = None
        self._targets = {}
        self._predictions = 0
        self.checkpoint_id = CHECKPOINT_ID

    def predict(self, observation):
        if self.checkpoint_id is None:
            raise PolicyInferenceError("Reset the Octo policy before requesting actions")
        if observation.embodiment != "stretch3" or observation.schema_version != "1.0":
            raise ValueError("Octo expects the Stretch 3 observation schema 1.0")
        frame = np.asarray(observation.images.get("head"))
        if frame.ndim != 3 or frame.shape[2] != 3 or not frame.size or frame.dtype != np.uint8:
            raise ValueError("Octo requires a head RGB uint8 HWC image")
        time = float(observation.image_time)
        if not np.isfinite(time):
            raise ValueError("Octo requires a finite camera timestamp")

        # The head camera is mounted sideways in the native simulation stream.
        upright = Image.fromarray(np.rot90(frame, -1))
        image = np.asarray(upright.resize(IMAGE_SHAPE[1:3][::-1], Image.Resampling.BILINEAR))
        recent = self._previous_time is not None and 0 < time - self._previous_time <= 1.5 / MODEL_HZ
        frames = np.stack((self._previous_image if recent else image, image))
        prediction = self._request("/predict", {
            "instruction": self._prompt,
            "frames_rgb": base64.b64encode(frames.tobytes()).decode("ascii"),
            "timestep_pad_mask": [recent, True],
            "seed": (self.seed + self._predictions) % 2**32,
        })
        actions = np.asarray(prediction.get("actions"), dtype=float)
        if actions.shape != ACTION_SHAPE or not np.isfinite(actions).all():
            raise ValueError(f"Octo output must be a finite {ACTION_SHAPE} array")
        if np.any(np.abs(actions[:, [1, 3, 4, 5]]) > 1e-6):
            raise ValueError("CMU Stretch Octo outputs must have zero lateral and rotation deltas")

        joints = observation.state["joints"]
        measured = np.array([joints[name] for name in _JOINTS], dtype=float)
        if not np.isfinite(measured).all():
            raise ValueError("Octo requires finite measured extension and lift")
        # Accumulate absolute setpoints across predictions so sub-centimetre
        # increments still overcome servo lag. Limit lead over measured state to
        # one maximum training step before integrating the next increment.
        start = [self._targets.get(name, value) for name, value in zip(_JOINTS, measured)]
        start = np.clip(start, measured + self._action_min, measured + self._action_max)
        delta = np.clip(actions[0, list(_AXES)], self._action_min, self._action_max)
        targets = np.clip(start + delta, 0, _JOINT_MAX)
        joint_targets = {name: float(target) for name, target, change in zip(_JOINTS, targets, delta) if change != 0}
        command = Action(joint_targets=joint_targets, gripper=float(actions[0, 6] >= 0.5))

        self._targets.update(joint_targets)
        self._previous_image, self._previous_time = image, time
        self._predictions += 1
        # Replan after one 5 Hz action so the next history sample is 0.2 s later.
        return [command] * self.ticks_per_action


def create_policy(*, seed=0):
    url = os.environ.get("AIR5023_OCTO_URL", f"http://127.0.0.1:{SERVER_PORT}")
    timeout = float(os.environ.get("AIR5023_OCTO_TIMEOUT", "90"))
    return OctoPolicy(url, load("robot")["control_hz"], timeout, seed=seed)
