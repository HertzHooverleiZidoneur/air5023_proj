"""Save Stretch RGB observations with the control command applied after them."""

import json
import math

from PIL import Image

from manipulation.arm_controller import ARM_JOINTS
from vla.observation_adapter import STATE_ORDER, to_policy_input


class VLAEpisodeRecorder:
    def __init__(self, output, control_hz, instruction):
        self.output = output
        self.control_hz = control_hz
        self.instruction = instruction
        self.samples = 0
        self.camera_shapes = {}

    def __enter__(self):
        (self.output / "images").mkdir()
        self.stream = (self.output / "samples.jsonl").open("x", encoding="utf-8")
        return self

    def __exit__(self, *_args):
        self.stream.close()

    def record(self, observation, sample):
        inputs = to_policy_input(observation)
        before, image_time = inputs["state_time"], inputs["image_time"]
        after = sample["t"]
        if not math.isclose(image_time, before, rel_tol=0, abs_tol=1e-8):
            raise ValueError("Camera timestamp must match the pre-action state timestamp")
        if not math.isclose(after - before, 1 / self.control_hz, rel_tol=0, abs_tol=1e-8):
            raise ValueError("Expected one control period between observation and next state")
        if set(inputs["images"]) != {"head", "wrist"}:
            raise ValueError("Expected both head and wrist RGB images")

        images = {}
        for camera, frame in inputs["images"].items():
            shape = self.camera_shapes.setdefault(camera, list(frame.shape))
            if frame.dtype.name != "uint8" or frame.ndim != 3 or frame.shape[2] != 3 or list(frame.shape) != shape:
                raise ValueError(f"Expected consistent RGB uint8 HWC frames for {camera}")
            relative = f"images/{self.samples:06d}_{camera}.png"
            Image.fromarray(frame).save(self.output / relative, compress_level=2)
            images[camera] = relative

        self.stream.write(json.dumps({
            "sample_index": self.samples,
            "time_s": before,
            "image_time_s": image_time,
            "next_time_s": after,
            "phase": sample["phase"],
            "observation": {"state": inputs["state"].tolist(), "images": images},
            "action": {
                "joint_targets": dict(zip(ARM_JOINTS, sample["target_q"], strict=True)),
                "gripper": sample["gripper_command"],
                "base_velocity": [0.0, 0.0],
            },
        }) + "\n")
        self.samples += 1

    def finish(self, result):
        """Write the manifest once all control samples have been recorded."""
        self.stream.flush()
        manifest = {
            "schema_version": "stretch-vla-episode-1.0",
            "embodiment": "stretch3",
            "instruction": self.instruction,
            "samples": self.samples,
            "samples_file": "samples.jsonl",
            "control_hz": self.control_hz,
            "camera_hz": self.control_hz,
            "camera_shape_hwc": self.camera_shapes,
            "image_format": "RGB uint8 PNG, native camera orientation",
            "state_order": STATE_ORDER,
            "state_units": "metres and radians, gripper scaled using the calibrated aperture range",
            "action_semantics": "absolute joint targets in metres and radians; gripper 0 closed / 1 open; base v and w in m/s and rad/s",
            "alignment": "observation and images at time_s; action applied over the following control period",
            "result": result,
        }
        (self.output / "episode.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
