"""TEAM-06.3: model-agnostic dataset export.

The exporter requires semantic ``actions``.  Raw ``actuator_ctrl`` is never
accepted as a model action; 03 must provide an explicit action array/order, or
02/03 must agree on a documented mapping before export.
"""
from __future__ import annotations

from datetime import datetime, timezone
import re
import shutil
from pathlib import Path

import numpy as np

from .contract import DATASET_SCHEMA, ModelDataContract
from .io import discover_processed, ensure_new_directory, read_json, write_json
from .normalization import build_normalization, write_normalization

EXPORTER_VERSION = "1.0.0"


class MissingSemanticActions(ValueError):
    pass


def _slug(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._")
    return cleaned or "episode"


def _load_episode(directory: Path):
    report = read_json(directory / "report.json")
    with np.load(directory / "transitions.npz", allow_pickle=False) as archive:
        transitions = {name: archive[name].copy() for name in archive.files}
    for privileged in ("qpos", "qvel"):
        if privileged in transitions:
            raise ValueError(f"Processed episode {directory} still contains privileged field {privileged}")
    return report, transitions


def _map_state(report, transitions, contract: ModelDataContract):
    source_order = list(report["state_order"])
    source = transitions["state"]
    columns = []
    for field_name in contract.state_order:
        if field_name == "gripper":
            if "gripper" in source_order:
                columns.append(source[:, source_order.index("gripper")])
            elif contract.gripper_source in source_order:
                raw = source[:, source_order.index(contract.gripper_source)]
                columns.append(np.clip((raw + contract.gripper_offset) / contract.gripper_scale, 0.0, 1.0))
            else:
                raise ValueError(
                    f"Contract state field 'gripper' needs 'gripper' or "
                    f"'{contract.gripper_source}' in source state_order"
                )
        elif field_name in source_order:
            columns.append(source[:, source_order.index(field_name)])
        else:
            raise ValueError(f"Missing state field {field_name!r} in {source_order}")
    return np.column_stack(columns).astype(np.float64), source_order


def _map_actions(report, transitions, contract: ModelDataContract):
    field_name = contract.action_source_field
    if field_name not in transitions:
        raise MissingSemanticActions(
            f"Episode has no {field_name!r} array. actuator_ctrl is low-level "
            "MuJoCo control and cannot be exported as a model action. Ask 03 to "
            "record semantic actions or agree on an explicit mapping first."
        )
    semantics = str(report.get("action_semantics", "")).lower()
    if "low-level" in semantics or "actuator_ctrl" in semantics:
        raise MissingSemanticActions(
            f"Episode action_semantics is {report.get('action_semantics')!r}; "
            "the exporter requires explicit semantic actions."
        )
    source_order = report.get(contract.action_order_field)
    if not isinstance(source_order, (list, tuple)):
        raise MissingSemanticActions(
            f"Episode has {field_name!r} but no {contract.action_order_field!r} metadata"
        )
    source = transitions[field_name]
    if source.ndim != 2 or source.shape[1] != len(source_order):
        raise ValueError("Semantic action array shape does not match action_order")
    columns = []
    for field in contract.action_order:
        if field not in source_order:
            raise ValueError(f"Missing action field {field!r} in {source_order}")
        columns.append(source[:, source_order.index(field)])
    return np.column_stack(columns).astype(np.float64), list(source_order)


def _prepare_images(directory: Path, report, episode_id: str, output: Path,
                    contract: ModelDataContract, copy_images: bool,
                    image_stats_accumulator=None, link_images: bool = False):
    if not copy_images or not report.get("images"):
        return None
    image_root = Path(report["image_root"])
    target = output / "images" / episode_id
    target.mkdir(parents=True, exist_ok=True)
    index_entries = []
    for index in range(int(report["images"])):
        entry = {"index": index, "files": {}}
        for camera in contract.image_keys:
            source_path = image_root / f"{index:06d}_{camera}.png"
            if not source_path.exists():
                raise FileNotFoundError(f"Missing image {source_path}")
            destination = target / f"{index:06d}_{camera}.png"
            if contract.image_resize is None:
                if link_images:
                    try:
                        import os
                        os.link(source_path, destination)
                    except OSError:
                        shutil.copy2(source_path, destination)
                else:
                    shutil.copy2(source_path, destination)
            else:
                from PIL import Image
                with Image.open(source_path) as image:
                    image = image.convert(contract.image_color)
                    image = image.resize(contract.image_resize)
                    image.save(destination)
            entry["files"][camera] = str(destination.relative_to(output))
            if image_stats_accumulator is not None:
                from PIL import Image
                with Image.open(destination) as image:
                    array = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
                    image_stats_accumulator[0] += array.sum(axis=(0, 1))
                    image_stats_accumulator[1] += array.shape[0] * array.shape[1]
                    image_stats_accumulator[2] += np.square(array).sum(axis=(0, 1))
        index_entries.append(entry)
    write_json(target / "index.json", {
        "schema_version": "image-index-1.0",
        "episode": episode_id,
        "images": index_entries,
    })
    return str(target.relative_to(output))


def _image_stats(accumulator):
    if accumulator is None or accumulator[1] == 0:
        return None
    total_pixels = float(accumulator[1])
    mean = accumulator[0] / total_pixels
    variance = np.maximum(accumulator[2] / total_pixels - np.square(mean), 0.0)
    return {
        "count_pixels": int(accumulator[1]),
        "mean": mean.tolist(),
        "std": np.sqrt(variance).tolist(),
        "color": "RGB",
        "scale": "0..1",
    }


def export_dataset(episodes, output, contract: ModelDataContract, split: dict, *,
                   copy_images: bool = True, link_images: bool = False) -> dict:
    directories = [Path(path) for path in episodes]
    if not directories:
        raise ValueError("No processed episodes supplied")
    split_map = {entry["id"]: entry["split"] for entry in split["episodes"]}
    missing_assignments = []
    for directory in directories:
        report = read_json(directory / "report.json")
        episode = report.get("episode_id") or directory.name
        if episode not in split_map:
            missing_assignments.append(episode)
    if missing_assignments:
        raise ValueError(f"Episodes missing from split manifest: {missing_assignments}")
    output = ensure_new_directory(output)
    (output / "episodes").mkdir()
    entries = []
    train_states = []
    train_actions = []
    train_ids = []
    image_stats_accumulator = [np.zeros(3, dtype=np.float64), 0, np.zeros(3, dtype=np.float64)] \
        if contract.image_normalize else None

    for directory in directories:
        report, transitions = _load_episode(directory)
        if bool(report.get("vla_training_dataset", False)):
            raise ValueError(f"Processed episode {directory} is already marked as a training dataset")
        episode_id = report.get("episode_id") or directory.name
        split_name = split_map[episode_id]
        state, _ = _map_state(report, transitions, contract)
        actions, _ = _map_actions(report, transitions, contract)
        save_name = _slug(episode_id)
        np.savez_compressed(
            output / "episodes" / f"{save_name}.npz",
            time=transitions["time"],
            next_time=transitions["next_time"],
            state=state,
            actions=actions,
            image_index=transitions["image_index"],
            image_time=transitions["image_time"],
        )
        image_dir = _prepare_images(
            directory, report, save_name, output, contract, copy_images,
            image_stats_accumulator if split_name == "train" else None,
            link_images=link_images,
        )
        if split_name == "train":
            train_states.append(state)
            train_actions.append(actions)
            train_ids.append(episode_id)
        entries.append({
            "id": episode_id,
            "split": split_name,
            "npz": f"episodes/{save_name}.npz",
            "images": image_dir,
            "samples": int(report["samples"]),
            "images_count": int(report.get("images", 0)),
            "success": bool(report.get("result", {}).get("success", False)),
            "scene_sha256": report.get("scene_sha256"),
            "seed": report.get("seed"),
            "source": str(directory.resolve()),
            "provenance": report.get("provenance", {}),
        })

    if not train_states:
        raise ValueError("Split has no train episodes; cannot generate normalization statistics")
    normalization = build_normalization(
        np.vstack(train_states), np.vstack(train_actions),
        train_episodes=train_ids, image_stats=_image_stats(image_stats_accumulator),
    )
    write_normalization(output / "normalization.json", normalization)

    dataset = {
        "schema_version": DATASET_SCHEMA,
        "exporter_version": EXPORTER_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "contract": contract.to_dict(),
        "split": {
            "schema_version": split.get("schema_version"),
            "seed": split.get("seed"),
            "ratios": split.get("ratios"),
            "counts": split.get("counts"),
        },
        "episodes": sorted(entries, key=lambda item: item["id"]),
        "normalization": "normalization.json",
        "privileged_fields_excluded": ["qpos", "qvel"],
        "vla_training_dataset": True,
        "requires_model_adapter": True,
        "notes": (
            "State/action fields are named and units are documented. A checkpoint-specific "
            "adapter must map them to the model tensor layout and apply normalization.json."
        ),
    }
    write_json(output / "dataset.json", dataset)
    return dataset


def export_from_root(root, output, contract: ModelDataContract, split: dict, *,
                     copy_images: bool = True, link_images: bool = False) -> dict:
    return export_dataset(discover_processed(root), output, contract, split,
                          copy_images=copy_images, link_images=link_images)
