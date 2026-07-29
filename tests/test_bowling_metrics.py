import numpy as np
import pandas as pd

from cricket_analysis.bowling_metrics import (
    LOWER_BODY_CLEAN_POINTS,
    arm_metrics,
    clean_lower_body_pose,
    front_leg_brace_label,
)


def test_front_leg_brace_label_thresholds():
    # Straight and held: braced.
    assert front_leg_brace_label(170.0, 170.0) == "braced"
    assert front_leg_brace_label(156.0, 152.0) == "braced"  # 4 deg flexion
    # Slightly bent at landing or moderate give: soft/absorbing.
    assert front_leg_brace_label(150.0, 150.0) == "soft/absorbing"
    assert front_leg_brace_label(170.0, 160.0) == "soft/absorbing"  # 10 deg
    # Deep bend or large collapse: collapsing.
    assert front_leg_brace_label(135.0, 135.0) == "collapsing"
    assert front_leg_brace_label(170.0, 150.0) == "collapsing"  # 20 deg


def test_arm_metrics_vertical_arm():
    # Wrist straight above the shoulder, elbow in line: fully extended arm
    # pointing up -> elbow angle 180, arm angle from vertical 0.
    tracked = {
        "right_shoulder": np.array([0.0, 100.0]),
        "right_elbow": np.array([0.0, 50.0]),
        "right_wrist": np.array([0.0, 0.0]),
    }
    metrics = arm_metrics(tracked, "right")
    assert abs(metrics["bowling_elbow_angle_deg"] - 180.0) < 1e-9
    assert abs(metrics["bowling_elbow_bend_deg"] - 0.0) < 1e-9
    assert abs(metrics["bowling_arm_angle_from_vertical_deg"] - 0.0) < 1e-9
    assert metrics["bowling_arm_above_horizontal"] is True


def test_arm_metrics_left_arm_and_missing_points():
    tracked = {
        "left_shoulder": np.array([0.0, 0.0]),
        "left_elbow": None,
        "left_wrist": np.array([10.0, 10.0]),  # below the shoulder
    }
    metrics = arm_metrics(tracked, "left")
    assert metrics["bowling_elbow_angle_deg"] is None
    assert metrics["bowling_elbow_bend_deg"] is None
    assert metrics["bowling_arm_above_horizontal"] is False


def _clean_pose_demo_df():
    """The prototype's own self-check data (analyze-bowling.py
    _demo_clean_pose_outlier_check): one wild left-knee outlier at frame 2."""
    rows = []
    knee_y = [10.0, 11.0, 260.0, 13.0, 14.0, 15.0, 16.0]
    for frame_idx, y in enumerate(knee_y):
        row = {
            "frame": frame_idx,
            "left_hip_x": 0.0,
            "left_hip_y": 0.0,
            "left_knee_x": 0.0,
            "left_knee_y": y,
            "left_ankle_x": 0.0,
            "left_ankle_y": 30.0,
            "right_hip_x": 20.0,
            "right_hip_y": 0.0,
            "right_knee_x": 20.0,
            "right_knee_y": 12.0 + frame_idx,
            "right_ankle_x": 20.0,
            "right_ankle_y": 30.0,
        }
        for point in LOWER_BODY_CLEAN_POINTS:
            row[f"{point}_conf"] = 0.9
        rows.append(row)
    return pd.DataFrame(rows)


def test_clean_lower_body_pose_matches_prototype_self_check():
    demo_df = clean_lower_body_pose(_clean_pose_demo_df(), fps_value=30.0)
    assert bool(demo_df.loc[2, "left_knee_outlier"])
    assert bool(demo_df.loc[2, "left_knee_interpolated"])
    assert abs(float(demo_df.loc[2, "left_knee_clean_y"]) - 12.0) < 1.0
    assert not pd.isna(demo_df.loc[2, "left_knee_angle_clean_deg"])
    # The port also produces the right-leg clean angle (the prototype only
    # needed the left because it assumed a right-arm bowler).
    assert "right_knee_angle_clean_deg" in demo_df
    assert not demo_df["right_knee_angle_clean_deg"].dropna().empty
