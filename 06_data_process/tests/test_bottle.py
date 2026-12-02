import numpy as np

from perception.bottle import BottleEstimator, BottleEstimatorConfig


def make_bottle_frame(*, wall=False):
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    if wall:
        image[10:50, 5:65] = (255, 0, 0)
    # white/light bottle body
    image[35:82, 40:62] = (230, 235, 240)
    # red cap
    image[24:35, 45:56] = (200, 10, 20)
    return image


def test_bottle_estimator_returns_rgb_target_without_world_position():
    estimator = BottleEstimator(BottleEstimatorConfig())
    target = estimator.estimate(make_bottle_frame(), timestamp=1.25, camera="head")
    assert target.valid, target.reason
    assert target.label == "bottle"
    assert target.frame == "camera_pixel"
    assert target.position_world is None
    assert target.bbox_xywh is not None
    assert target.confidence > 0.35
    assert target.timestamp == 1.25


def test_bottle_estimator_rejects_missing_cap_and_large_red_wall():
    estimator = BottleEstimator(BottleEstimatorConfig())
    assert not estimator.estimate(np.zeros((100, 100, 3), dtype=np.uint8)).valid
    wall = np.zeros((100, 100, 3), dtype=np.uint8)
    wall[5:50, 5:70] = (255, 0, 0)
    assert not estimator.estimate(wall).valid
