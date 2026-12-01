"""Octo Small 1.5 and its CMU Stretch inference contract."""
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT_REPO = "rail-berkeley/octo-small-1.5"
CHECKPOINT_REVISION = "dc9aa3019f764726c770814b27e4ab0fc6e32a58"
CHECKPOINT_ID = f"{CHECKPOINT_REPO}@{CHECKPOINT_REVISION}"
CHECKPOINT_DIR = ROOT / ".cache/octo/model"
CHECKPOINT_STEP = 300_000
DATASET = "cmu_stretch"
MODEL_HZ = 5
IMAGE_SHAPE = (2, 256, 256, 3)  # history, height, width, channels
ACTION_SHAPE = (4, 7)  # horizon, dx/dy/dz, droll/dpitch/dyaw, open
SERVER_PORT = 8765
