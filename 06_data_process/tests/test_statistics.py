import json

from dataset.processor import process_episode
from dataset.statistics import summarize_processed, write_summary
from helpers import make_raw_episode


def test_summary_counts_episodes_and_success(tmp_path):
    root = tmp_path / "processed"
    root.mkdir()
    for index in range(2):
        raw = make_raw_episode(tmp_path / f"raw{index}", samples=2, images=0,
                               success=index == 0)
        process_episode(raw, root / f"ep{index}", copy_images=False)
    summary = summarize_processed(root)
    assert summary["totals"]["episodes"] == 2
    assert summary["totals"]["samples"] == 4
    assert summary["totals"]["successes"] == 1
    assert summary["totals"]["failures"] == 1
    assert summary["quality"]["excluded_privileged_fields"] == {"qpos": 2, "qvel": 2}
    path = write_summary(tmp_path / "summary.json", summary)
    assert json.loads(path.read_text())["totals"]["episodes"] == 2
