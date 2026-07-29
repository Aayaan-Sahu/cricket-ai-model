import numpy as np
import pandas as pd

from cricket_analysis.calibration import (
    HEAD_TO_ANKLE_FRACTION,
    estimate_px_per_cm,
    to_cm,
    to_frac_height,
)


def _series(values):
    return pd.Series(values, dtype=float)


def test_estimate_px_per_cm_recovers_known_scale():
    # Synthetic camera: 5 px per cm, player 180 cm tall standing upright, so
    # head-to-ankle extent = 0.897 * 180 * 5 px.
    px_per_cm_true = 5.0
    extent_px = HEAD_TO_ANKLE_FRACTION * 180.0 * px_per_cm_true
    n = 40
    head_y = _series([100.0] * n)
    ankle_y = _series([100.0 + extent_px] * n)
    valid = pd.Series([True] * n)

    calibration = estimate_px_per_cm(head_y, ankle_y, valid, height_cm=180)
    assert calibration is not None
    assert abs(calibration["px_per_cm"] - px_per_cm_true) < 0.01
    assert calibration["visible_fraction"] == 1.0
    assert calibration["sample_frames"] == n
    assert calibration["height_cm"] == 180.0


def test_estimate_uses_upright_tail_not_crouch():
    # Player crouched (smaller extent) most of the clip, upright for a few
    # frames — the 95th percentile should track the upright extent.
    upright = 800.0
    crouched = 500.0
    extents = [crouched] * 90 + [upright] * 10
    head_y = _series([0.0] * 100)
    ankle_y = _series(extents)
    valid = pd.Series([True] * 100)

    calibration = estimate_px_per_cm(head_y, ankle_y, valid, height_cm=175)
    assert calibration is not None
    # 95th percentile of the mixture sits at the upright value.
    assert calibration["standing_extent_px"] >= crouched
    assert calibration["standing_extent_px"] <= upright
    assert calibration["standing_extent_px"] > 700.0


def test_estimate_rejects_thin_or_bad_input():
    # Too few valid frames.
    head_y = _series([0.0] * 5)
    ankle_y = _series([500.0] * 5)
    valid = pd.Series([True] * 5)
    assert estimate_px_per_cm(head_y, ankle_y, valid, height_cm=175) is None

    # No height.
    head_y = _series([0.0] * 50)
    ankle_y = _series([500.0] * 50)
    valid = pd.Series([True] * 50)
    assert estimate_px_per_cm(head_y, ankle_y, valid, height_cm=None) is None
    assert estimate_px_per_cm(head_y, ankle_y, valid, height_cm=0) is None
    assert estimate_px_per_cm(head_y, ankle_y, valid, height_cm=float("nan")) is None

    # Inverted geometry (ankle above head) never yields a calibration.
    assert estimate_px_per_cm(ankle_y, head_y, valid, height_cm=175) is None

    # All frames invalid.
    assert estimate_px_per_cm(head_y, ankle_y, pd.Series([False] * 50), height_cm=175) is None


def test_to_cm():
    calibration = {"px_per_cm": 5.0}
    assert to_cm(50.0, calibration) == 10.0
    assert to_cm(None, calibration) is None
    assert to_cm(50.0, None) is None
    assert to_cm(33.3, calibration, decimals=2) == 6.66


def test_to_frac_height():
    # 175 cm at 5 px/cm -> standing height is 875 px.
    calibration = {"height_cm": 175.0, "px_per_cm": 5.0}
    assert to_frac_height(87.5, calibration) == 0.1
    assert to_frac_height(120.0, calibration) == 0.1371
    assert to_frac_height(None, calibration) is None
    assert to_frac_height(87.5, None) is None
    # px_per_cm alone isn't enough — the height is the normalizer.
    assert to_frac_height(87.5, {"px_per_cm": 5.0}) is None
