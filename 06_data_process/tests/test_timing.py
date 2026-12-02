import numpy as np
import pytest

from dataset.timing import align_image_indices, alignment_report, nearest_prior_index


def test_nearest_prior_and_alignment():
    image_times = np.array([0.05, 0.15])
    next_times = np.array([0.05, 0.10, 0.15, 0.20])
    indices, delays = align_image_indices(next_times, image_times, 0.10)
    assert indices.tolist() == [0, 0, 1, 1]
    np.testing.assert_allclose(delays, [0.0, 0.05, 0.0, 0.05])
    report = alignment_report(next_times, image_times, 10)
    assert report["images_used"] == 2
    assert report["max_delay_seconds"] == pytest.approx(0.05)


def test_no_prior_image_or_excess_delay_rejected():
    assert nearest_prior_index([0.05], 0.01) == (None, float("inf"))
    with pytest.raises(ValueError):
        align_image_indices([0.01], [0.05], 0.10)
    with pytest.raises(ValueError):
        align_image_indices([0.30], [0.05], 0.10)
