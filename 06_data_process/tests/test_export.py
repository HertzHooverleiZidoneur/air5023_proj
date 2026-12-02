import json
from pathlib import Path

import numpy as np
import pytest

from dataset.contract import load_model_contract
from dataset.export import MissingSemanticActions, export_from_root
from dataset.processor import process_episode
from dataset.split import split_processed
from helpers import make_raw_episode

CONTRACT = Path(__file__).resolve().parents[1] / "configs" / "round_table_contract.yaml"


def build_processed(root, count=3, actions=True):
    raw_root = root / "raw"
    raw_root.mkdir()
    processed_root = root / "processed"
    processed_root.mkdir()
    for index in range(count):
        raw = make_raw_episode(raw_root / f"ep{index}", images=2,
                               include_actions=actions)
        process_episode(raw, processed_root / f"ep{index}", copy_images=True)
    return processed_root


def test_export_generates_versioned_dataset_and_train_only_stats(tmp_path):
    processed_root = build_processed(tmp_path, count=3)
    split = split_processed(processed_root, seed=7, train=0.6, val=0.2, test=0.2)
    contract = load_model_contract(CONTRACT)
    dataset = export_from_root(processed_root, tmp_path / "dataset", contract, split)

    assert dataset["vla_training_dataset"] is True
    assert dataset["contract"]["name"] == "g1_round_table_delivery_v1"
    assert dataset["split"]["counts"] == split["counts"]
    with np.load(tmp_path / "dataset" / "episodes" / "ep0.npz", allow_pickle=False) as archive:
        assert archive["state"].shape[1] == len(contract.state_order)
        assert archive["actions"].shape[1] == len(contract.action_order)
        assert "qpos" not in archive.files and "qvel" not in archive.files
        # gripper_raw=0 -> (0 + 0.376) / 0.936
        np.testing.assert_allclose(archive["state"][0, -1], 0.376 / 0.936)
    normalization = json.loads((tmp_path / "dataset" / "normalization.json").read_text())
    assert normalization["source"] == "train split only"
    assert len(normalization["train_episodes"]) == split["counts"]["train"]
    assert normalization["state"]["count"] > 0
    assert (tmp_path / "dataset" / "images" / "ep0" / "index.json").exists()


def test_export_rejects_missing_semantic_actions(tmp_path):
    processed_root = build_processed(tmp_path, count=2, actions=False)
    split = split_processed(processed_root, seed=1)
    contract = load_model_contract(CONTRACT)
    with pytest.raises(MissingSemanticActions):
        export_from_root(processed_root, tmp_path / "dataset", contract, split)


def test_export_rejects_low_level_action_semantics(tmp_path):
    raw_root = tmp_path / "raw"
    raw = make_raw_episode(raw_root / "ep0", images=2, include_actions=True)
    metadata = json.loads((raw / "episode.json").read_text())
    metadata["action_semantics"] = "low-level actuator control"
    (raw / "episode.json").write_text(json.dumps(metadata))
    processed_root = tmp_path / "processed"
    processed_root.mkdir()
    process_episode(raw, processed_root / "ep0", copy_images=True)
    split = split_processed(processed_root, seed=2)
    contract = load_model_contract(CONTRACT)
    with pytest.raises(MissingSemanticActions):
        export_from_root(processed_root, tmp_path / "dataset", contract, split)
