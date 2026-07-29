"""Integration test of the batting scoring path on synthetic tracking data.

Builds a frame dataframe that looks like one clean shot — quiet setup, a
trigger movement, a fast straight swing, quiet follow-through — and runs the
real segmentation + metrics + payload assembly. This locks the whole
post-detection pipeline deterministically (no video, no models).
"""

import numpy as np
import pandas as pd

from cricket_analysis.batting import _shot_payload, batting_coverage
from cricket_analysis.batting_metrics import (
    batting_consistency_report,
    batting_metrics_for_event,
    segment_shots,
)

FPS = 30.0
N = 240
FRAME_SIZE = (1280, 720)

SETUP_END = 90
TRIGGER_START, TRIGGER_END = 95, 108
SWING_START, SWING_PEAK, SWING_END = 115, 126, 138


def _jitter(i, scale, phase=0.0):
    """Small deterministic wobble so robust MADs are non-zero."""
    return scale * (1.5 + np.sin(0.7 * i + phase))


def make_frame_df():
    rows = []
    for i in range(N):
        in_trigger = TRIGGER_START <= i <= TRIGGER_END
        in_swing = SWING_START <= i <= SWING_END

        # Front foot strides out during the swing.
        front_x = 300.0 + (60.0 if i >= SWING_PEAK else (
            60.0 * (i - SWING_START) / (SWING_PEAK - SWING_START) if in_swing else 0.0))
        front_y = 600.0
        back_x, back_y = 400.0, 600.0

        # Bat tip: the backlift completes BEFORE the fast downswing begins.
        # The energy z-scores saturate as soon as swing speed appears, so the
        # detected "contact" sits near the start of the speed ramp — the
        # backlift top must already be behind it, as in a real swing.
        LIFT_START, LIFT_END = 105, 112
        if i < LIFT_START:
            bat_x, bat_y = 420.0, 420.0
        elif i < LIFT_END:
            t = (i - LIFT_START) / (LIFT_END - LIFT_START)
            bat_x, bat_y = 420.0 - 4.0 * t, 420.0 - 160.0 * t
        elif i < SWING_PEAK:
            # Straight-line descent from the top (416, 260) to contact (350, 640).
            t = (i - LIFT_END) / (SWING_PEAK - LIFT_END)
            bat_x, bat_y = 416.0 - 66.0 * t, 260.0 + 380.0 * t
        else:
            bat_x, bat_y = 350.0, 640.0

        # Speeds stay quiet through the lift and ramp during the downswing.
        RAMP_START = 114
        half_width = max(SWING_PEAK - RAMP_START, SWING_END - SWING_PEAK)
        swing_shape = max(0.0, 1.0 - abs(i - SWING_PEAK) / half_width)
        fast = RAMP_START <= i <= SWING_END
        bat_speed = 900.0 * swing_shape if fast else _jitter(i, 3.0)
        hand_speed = 500.0 * swing_shape if fast else _jitter(i, 2.5, 1.0)
        foot_speed = 260.0 if in_trigger else _jitter(i, 2.0, 2.0)

        rows.append({
            "frame": i,
            "time_sec": i / FPS,
            "detection_method": "head_keypoints",
            "raw_head_x": 355.0,
            "raw_head_y": 200.0,
            "tracked_head_x": 355.0 + (5.0 if in_swing else 0.0),
            "tracked_head_y": 200.0,
            "bat_tip_x": bat_x,
            "bat_tip_y": bat_y,
            "bat_tip_conf": 0.8,
            "bat_tip_source": "detected",
            "bat_angle_deg": 80.0 - (60.0 * (i - SWING_START) / (SWING_END - SWING_START) if in_swing else 0.0),
            "front_knee_x": 340.0,
            "front_knee_y": 500.0,
            "front_foot_x": front_x,
            "front_foot_y": front_y,
            "front_foot_conf": 0.9,
            "back_foot_x": back_x,
            "back_foot_y": back_y,
            "back_foot_conf": 0.9,
            "stance_width": abs(back_x - front_x),
            "left_knee_x": 340.0,
            "left_knee_y": 500.0,
            "right_knee_x": 380.0,
            "right_knee_y": 500.0,
            "shoulder_midpoint_x": 360.0,
            "shoulder_midpoint_y": 280.0,
            "hip_midpoint_x": 362.0,
            "hip_midpoint_y": 430.0,
            "hand_midpoint_x": 400.0,
            "hand_midpoint_y": 400.0,
            "left_shoulder_x": 330.0,
            "left_shoulder_y": 280.0,
            "right_shoulder_x": 390.0,
            "right_shoulder_y": 280.0,
            "body_scale": 150.0,
            "bat_tip_speed": bat_speed,
            "front_foot_speed": foot_speed,
            "back_foot_speed": _jitter(i, 2.0, 3.0),
            "hand_speed": hand_speed,
        })
    return pd.DataFrame(rows)


def test_synthetic_swing_is_segmented_and_scored():
    frame_df = make_frame_df()

    coverage = batting_coverage(frame_df)
    assert coverage["scored"] is True
    assert coverage["pose_frac"] == 1.0
    assert coverage["bat_detected_frac"] == 1.0

    events, feature_df = segment_shots(frame_df, FPS, FRAME_SIZE)
    assert len(events) == 1, f"expected exactly one shot, got {len(events)}"
    event = events[0]
    # The detected swing must bracket the injected one. The exact peak frame
    # depends on z-score saturation, so only require it inside the swing.
    assert event["swing_start"] <= SWING_START + 3
    assert event["swing_end"] >= SWING_END - 3
    assert SWING_START - 8 <= event["swing_peak"] <= SWING_END

    metrics = batting_metrics_for_event(feature_df, event, FPS)
    assert metrics["setup_stance_width"] is not None
    assert metrics["stride_length_px"] is not None and metrics["stride_length_px"] > 0
    assert metrics["swing_straightness_mean"] is not None
    assert metrics["balance_label"] in ("good", "ok", "needs work")
    assert metrics["swing_label"] in ("good", "ok", "needs work")

    calibration = {"height_cm": 175.0, "px_per_cm": 4.0}
    shot = _shot_payload(metrics, event, calibration)
    assert shot["front_foot_stride"]["stride_length_cm"] > 0
    assert "head_movement_label" in shot["head"]

    consistency = batting_consistency_report([metrics, metrics])
    # Identical shots -> zero variation.
    assert consistency["stride_length_cv"] == 0.0
