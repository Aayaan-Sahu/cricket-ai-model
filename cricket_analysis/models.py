"""YOLO model loading.

Weights live at the repo root by default; the worker image copies them next to
the package and points CRICKET_WEIGHTS_DIR at that directory. Models are cached
per process — loading is the expensive part, inference reuses the instance.
"""

import os
from pathlib import Path

from ultralytics import YOLO

POSE_WEIGHTS = "yolo26n-pose.pt"
BAT_WEIGHTS = "best-bat-detector.pt"
BALL_WEIGHTS = "best-ball-detector.pt"

_cache: dict[str, YOLO] = {}


def weights_dir() -> Path:
    configured = os.environ.get("CRICKET_WEIGHTS_DIR")
    if configured:
        return Path(configured)
    # Repo root (this file lives in cricket_analysis/).
    return Path(__file__).resolve().parent.parent


def load_model(weights_name: str) -> YOLO:
    if weights_name not in _cache:
        path = weights_dir() / weights_name
        if not path.exists():
            raise FileNotFoundError(
                f"Model weights not found: {path}. "
                "Set CRICKET_WEIGHTS_DIR to the directory holding the .pt files."
            )
        _cache[weights_name] = YOLO(str(path))
    return _cache[weights_name]
