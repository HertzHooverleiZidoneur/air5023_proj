from dataset.split import (
    assert_no_leakage, load_split, split_episodes, split_processed, write_split,
)
from helpers import make_raw_episode
from dataset.processor import process_episode


def make_episodes(root, count=5):
    episodes = []
    for index in range(count):
        episodes.append(make_raw_episode(root / f"ep{index}", samples=2, images=0,
                                         success=index % 2 == 0))
    return episodes


def test_episode_level_split_is_deterministic_and_exclusive(tmp_path):
    episodes = make_episodes(tmp_path / "raw", 5)
    first = split_episodes(episodes, seed=7, train=0.6, val=0.2, test=0.2)
    second = split_episodes(episodes, seed=7, train=0.6, val=0.2, test=0.2)
    assert first == second
    assert_no_leakage(first)
    assigned = [entry["id"] for entry in first["episodes"]]
    assert len(assigned) == len(set(assigned)) == 5
    assert sum(first["counts"].values()) == 5
    assert first["counts"]["train"] >= 1


def test_split_written_and_loaded(tmp_path):
    episodes = make_episodes(tmp_path / "raw", 3)
    split = split_episodes(episodes, seed=3)
    path = write_split(tmp_path / "split.json", split)
    loaded = load_split(path)
    assert loaded["counts"] == split["counts"]


def test_processed_split_uses_report_ids(tmp_path):
    raw = make_episodes(tmp_path / "raw", 3)
    processed_root = tmp_path / "processed"
    processed_root.mkdir()
    for episode in raw:
        process_episode(episode, processed_root / episode.name, copy_images=False)
    split = split_processed(processed_root, seed=4)
    assert sum(split["counts"].values()) == 3
    assert_no_leakage(split)
