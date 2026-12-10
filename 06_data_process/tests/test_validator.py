from pathlib import Path

import numpy as np
import pytest

from dataset.validator import validate_episode
from dataset.contract import EpisodeValidationError
from helpers import make_raw_episode


def rewrite(directory, data):
    np.savez_compressed(directory / "trajectory.npz", **data)


def test_valid_episode_passes(tmp_path):
    episode = make_raw_episode(tmp_path / "ep", images=2)
    report = validate_episode(episode)
    assert report.valid, report.errors
    assert report.metrics["samples"] == 4
    assert report.metrics["images"] == 2
    assert report.metrics["duplicate_transitions"] == 0


def test_nonfinite_state_rejected(tmp_path):
    episode = make_raw_episode(tmp_path / "ep")
    data = dict(np.load(episode / "trajectory.npz"))
    data["state"][0, 0] = np.nan
    rewrite(episode, data)
    report = validate_episode(episode)
    assert not report.valid
    assert any("non-finite" in error for error in report.errors)


def test_time_gap_rejected(tmp_path):
    episode = make_raw_episode(tmp_path / "ep")
    data = dict(np.load(episode / "trajectory.npz"))
    data["time"][2] += 0.01
    data["next_time"][2] += 0.01
    rewrite(episode, data)
    report = validate_episode(episode)
    assert not report.valid
    assert any("discontinuous" in error for error in report.errors)


def test_missing_image_rejected(tmp_path):
    episode = make_raw_episode(tmp_path / "ep", images=2)
    (episode / "images" / "000001_head.png").unlink()
    report = validate_episode(episode)
    assert not report.valid
    assert any("missing RGB" in error for error in report.errors)


def test_corrupt_image_decode_rejected(tmp_path):
    episode = make_raw_episode(tmp_path / "ep", images=2)
    (episode / "images" / "000000_head.png").write_bytes(b"not a png")
    report = validate_episode(episode)
    assert not report.valid
    assert any("unreadable image" in error for error in report.errors)


def test_duplicate_timestamp_rejected(tmp_path):
    episode = make_raw_episode(tmp_path / "ep")
    data = dict(np.load(episode / "trajectory.npz"))
    data["time"][1] = data["time"][0]
    data["next_time"][1] = data["next_time"][0]
    rewrite(episode, data)
    report = validate_episode(episode)
    assert not report.valid
    assert any("duplicate timestamps" in error or "not strictly increasing" in error
               for error in report.errors)


def test_metadata_sample_mismatch_rejected(tmp_path):
    episode = make_raw_episode(tmp_path / "ep")
    import json
    metadata = json.loads((episode / "episode.json").read_text())
    metadata["samples"] = 99
    (episode / "episode.json").write_text(json.dumps(metadata))
    report = validate_episode(episode)
    assert not report.valid


def test_actions_require_action_order(tmp_path):
    episode = make_raw_episode(tmp_path / "ep", include_actions=True)
    import json
    metadata = json.loads((episode / "episode.json").read_text())
    metadata.pop("action_order")
    (episode / "episode.json").write_text(json.dumps(metadata))
    report = validate_episode(episode)
    assert not report.valid
    assert any("action_order" in error for error in report.errors)


def test_strict_raises(tmp_path):
    episode = make_raw_episode(tmp_path / "ep")
    data = dict(np.load(episode / "trajectory.npz"))
    data["state"][0, 0] = np.inf
    rewrite(episode, data)
    with pytest.raises(EpisodeValidationError):
        validate_episode(episode, strict=True)


def test_privileged_fields_warning(tmp_path):
    episode = make_raw_episode(tmp_path / "ep", include_privileged=True)
    import json
    metadata = json.loads((episode / "episode.json").read_text())
    metadata.pop("privileged_fields")
    (episode / "episode.json").write_text(json.dumps(metadata))
    report = validate_episode(episode)
    assert report.valid
    assert any("privileged field" in warning for warning in report.warnings)
