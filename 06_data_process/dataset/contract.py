"""Versioned contracts shared by TEAM-03/06/02 data tooling."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

EPISODE_SCHEMA = "episode-1.0"
PROCESSED_SCHEMA = "processed-episode-1.0"
DATASET_SCHEMA = "dataset-1.0"
SPLIT_SCHEMA = "split-1.0"
MODEL_CONTRACT_SCHEMA = "model-data-contract-1.0"

REQUIRED_METADATA_KEYS = (
    "schema_version", "samples", "state_order", "actuator_order", "images",
    "control_hz", "camera_hz", "action_semantics", "state_units", "instruction",
    "controller", "seed", "scene_sha256", "result",
)
REQUIRED_ARRAYS = (
    "time", "next_time", "state", "next_state", "actuator_ctrl",
    "image_index", "image_time",
)
PRIVILEGED_FIELDS = ("qpos", "qvel")


class EpisodeValidationError(ValueError):
    def __init__(self, errors):
        self.errors = list(errors)
        super().__init__("; ".join(self.errors))


@dataclass(frozen=True)
class ModelDataContract:
    """A model-agnostic training data contract.

    A concrete checkpoint adapter can map these named fields to its own tensor
    layout.  The important boundary is that semantic ``actions`` are required;
    raw ``actuator_ctrl`` is deliberately not accepted as model actions.
    """

    schema_version: str
    name: str
    target_model: str | None
    state_order: tuple[str, ...]
    state_units: str
    gripper_source: str
    gripper_offset: float
    gripper_scale: float
    action_order: tuple[str, ...]
    action_source_field: str
    action_order_field: str
    action_semantics: str
    image_keys: tuple[str, ...]
    image_color: str
    image_resize: tuple[int, int] | None
    image_normalize: bool
    normalize_state: bool
    normalize_action: bool

    @classmethod
    def from_mapping(cls, mapping: dict) -> "ModelDataContract":
        if mapping.get("schema_version") != MODEL_CONTRACT_SCHEMA:
            raise ValueError(f"Unsupported model data contract schema: {mapping.get('schema_version')}")
        state = mapping["state"]
        action = mapping["action"]
        images = mapping.get("images", {})
        normalization = mapping.get("normalization", {})
        gripper = state.get("gripper", {})
        resize = images.get("resize")
        return cls(
            schema_version=mapping["schema_version"],
            name=str(mapping["name"]),
            target_model=mapping.get("target_model"),
            state_order=tuple(state["order"]),
            state_units=str(state.get("units", "")),
            gripper_source=str(gripper.get("source", "gripper_raw")),
            gripper_offset=float(gripper.get("offset", 0.376)),
            gripper_scale=float(gripper.get("scale", 0.936)),
            action_order=tuple(action["order"]),
            action_source_field=str(action.get("source_field", "actions")),
            action_order_field=str(action.get("source_order_field", "action_order")),
            action_semantics=str(action.get("semantics", "")),
            image_keys=tuple(images.get("keys", ("head", "wrist"))),
            image_color=str(images.get("color", "RGB")),
            image_resize=None if resize is None else (int(resize[0]), int(resize[1])),
            image_normalize=bool(images.get("normalize", False)),
            normalize_state=bool(normalization.get("state", True)),
            normalize_action=bool(normalization.get("action", True)),
        )

    def to_dict(self) -> dict:
        return {
            "schema_version": self.schema_version,
            "name": self.name,
            "target_model": self.target_model,
            "state": {
                "order": list(self.state_order),
                "units": self.state_units,
                "gripper": {
                    "source": self.gripper_source,
                    "offset": self.gripper_offset,
                    "scale": self.gripper_scale,
                },
            },
            "action": {
                "order": list(self.action_order),
                "source_field": self.action_source_field,
                "source_order_field": self.action_order_field,
                "semantics": self.action_semantics,
            },
            "images": {
                "keys": list(self.image_keys),
                "color": self.image_color,
                "resize": None if self.image_resize is None else list(self.image_resize),
                "normalize": self.image_normalize,
            },
            "normalization": {
                "state": self.normalize_state,
                "action": self.normalize_action,
            },
        }


def load_model_contract(path) -> ModelDataContract:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Model data contract not found: {path}")
    return ModelDataContract.from_mapping(yaml.safe_load(path.read_text()))
