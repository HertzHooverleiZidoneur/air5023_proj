import numpy as np
import pytest

from dataset.processor import process_episode
from dataset.validator import validate_episode
from helpers import make_raw_episode


def test_process_excludes_privileged_fields_and_writes_manifest(tmp_path):
    episode = make_raw_episode(tmp_path / "raw", images=2)
    output = tmp_path / "processed"
    report = process_episode(episode, output, copy_images=True)
    assert report["vla_training_dataset"] is False
    assert report["excluded_privileged_fields"] == ["qpos", "qvel"]
    with np.load(output / "transitions.npz", allow_pickle=False) as archive:
        assert "qpos" not in archive.files and "qvel" not in archive.files
        assert archive["state"].shape == (4, 11)
    assert (output / "report.json").exists()
    assert (output / "manifest.json").exists()
    assert (output / "images" / "000000_head.png").exists()
    assert report["image_root"].endswith("images")


def test_process_rejects_invalid_without_creating_output(tmp_path):
    episode = make_raw_episode(tmp_path / "raw")
    data = dict(np.load(episode / "trajectory.npz"))
    data["state"][0, 0] = np.nan
    np.savez_compressed(episode / "trajectory.npz", **data)
    output = tmp_path / "processed"
    with pytest.raises(ValueError):
        process_episode(episode, output)
    assert not output.exists()


def test_existing_output_rejected(tmp_path):
    episode = make_raw_episode(tmp_path / "raw")
    output = tmp_path / "processed"
    output.mkdir()
    with pytest.raises(FileExistsError):
        process_episode(episode, output)


def test_copy_images_false_keeps_source_reference(tmp_path):
    episode = make_raw_episode(tmp_path / "raw", images=2)
    output = tmp_path / "processed"
    report = process_episode(episode, output, copy_images=False)
    assert report["image_root"] == str((episode / "images").resolve())
    assert not (output / "images").exists()
