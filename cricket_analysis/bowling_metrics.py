"""Bowling delivery metrics: pose cleanup, landing detection, arm
straightness, and front-leg brace.

Ported from analyze-bowling.py. Mechanical changes only: `fps` is a
parameter, and the bowling-arm / front-leg side is parameterized instead of
hardcoding a right-arm bowler (bowling-arm columns are written as
`bowling_*`; the front/back ankle columns are resolved by name).

The brace thresholds (140/155 deg, 5/15 deg flexion) are the prototype's and
are uncited — docs/MODEL-STATUS.md Q8. The ICC 15-degree elbow-extension rule
is the only properly sourced number here.
"""

import numpy as np
import pandas as pd

from cricket_analysis.common import joint_angle_deg
from cricket_analysis.tracking import smooth_signal

LOWER_BODY_CLEAN_CONF_THRESHOLD = 0.35
LOWER_BODY_CLEAN_POINTS = (
    "left_hip",
    "left_knee",
    "left_ankle",
    "right_hip",
    "right_knee",
    "right_ankle",
)
LOWER_BODY_CLEAN_MAD_WINDOW = 7
LOWER_BODY_CLEAN_MAD_MULTIPLIER = 6.0
LOWER_BODY_CLEAN_MAD_FLOOR_PX = 30.0
LOWER_BODY_CLEAN_INTERPOLATE_LIMIT = 5
LOWER_BODY_CLEAN_SAVGOL_COEFFS = np.array([-3.0, 12.0, 17.0, 12.0, -3.0]) / 35.0

BALL_RELEASE_DISTANCE_PX = 35.0


def arm_metrics(tracked_arms, arm):
    """Bowling-arm elbow/arm angles. `arm` is "right" or "left"."""
    shoulder = tracked_arms[f"{arm}_shoulder"]
    elbow = tracked_arms[f"{arm}_elbow"]
    wrist = tracked_arms[f"{arm}_wrist"]
    elbow_angle = joint_angle_deg(shoulder, elbow, wrist)

    arm_angle = None
    above_horizontal = None
    if shoulder is not None and wrist is not None:
        vector = np.array(wrist, dtype=float) - np.array(shoulder, dtype=float)
        length = np.linalg.norm(vector)
        if length > 0:
            vertical_up = np.array([0.0, -1.0])
            cosine = np.clip(np.dot(vector, vertical_up) / length, -1.0, 1.0)
            arm_angle = float(np.degrees(np.arccos(cosine)))
            above_horizontal = bool(wrist[1] <= shoulder[1])

    return {
        "bowling_elbow_angle_deg": elbow_angle,
        "bowling_elbow_bend_deg": None if elbow_angle is None else 180.0 - elbow_angle,
        "bowling_arm_angle_from_vertical_deg": arm_angle,
        "bowling_arm_above_horizontal": above_horizontal,
    }


def rolling_mad_point_outliers(x, y):
    med_x = x.rolling(
        window=LOWER_BODY_CLEAN_MAD_WINDOW,
        center=True,
        min_periods=3,
    ).median()
    med_y = y.rolling(
        window=LOWER_BODY_CLEAN_MAD_WINDOW,
        center=True,
        min_periods=3,
    ).median()
    residual = np.hypot(x - med_x, y - med_y)
    local_median = residual.rolling(
        window=LOWER_BODY_CLEAN_MAD_WINDOW,
        center=True,
        min_periods=3,
    ).median()
    local_mad = (residual - local_median).abs().rolling(
        window=LOWER_BODY_CLEAN_MAD_WINDOW,
        center=True,
        min_periods=3,
    ).median()
    threshold = np.maximum(
        LOWER_BODY_CLEAN_MAD_FLOOR_PX,
        local_median + LOWER_BODY_CLEAN_MAD_MULTIPLIER * 1.4826 * local_mad.fillna(0.0),
    )
    return residual > threshold


def savitzky_golay_smooth(series):
    values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    result = np.full(len(values), np.nan)
    valid = ~np.isnan(values)
    coeffs = LOWER_BODY_CLEAN_SAVGOL_COEFFS
    radius = len(coeffs) // 2

    start = 0
    while start < len(values):
        while start < len(values) and not valid[start]:
            start += 1
        end = start
        while end < len(values) and valid[end]:
            end += 1

        segment = values[start:end]
        if len(segment) < len(coeffs):
            result[start:end] = segment
        else:
            padded = np.pad(segment, radius, mode="edge")
            result[start:end] = np.convolve(padded, coeffs, mode="valid")
        start = end

    return pd.Series(result, index=series.index)


def clean_lower_body_pose(frame_df, fps_value=None):
    if frame_df.empty:
        return frame_df

    fps_value = 30.0 if fps_value is None else float(fps_value)

    for point in LOWER_BODY_CLEAN_POINTS:
        x_col = f"{point}_x"
        y_col = f"{point}_y"
        conf_col = f"{point}_conf"
        clean_x_col = f"{point}_clean_x"
        clean_y_col = f"{point}_clean_y"
        outlier_col = f"{point}_outlier"
        interpolated_col = f"{point}_interpolated"

        x = pd.to_numeric(frame_df.get(x_col), errors="coerce")
        y = pd.to_numeric(frame_df.get(y_col), errors="coerce")
        conf = pd.to_numeric(frame_df.get(conf_col), errors="coerce").fillna(0.0)
        invalid = (conf < LOWER_BODY_CLEAN_CONF_THRESHOLD) | x.isna() | y.isna()

        frame_df[clean_x_col] = x.mask(invalid)
        frame_df[clean_y_col] = y.mask(invalid)
        frame_df[outlier_col] = invalid
        frame_df[interpolated_col] = False

    for point in LOWER_BODY_CLEAN_POINTS:
        clean_x_col = f"{point}_clean_x"
        clean_y_col = f"{point}_clean_y"
        outlier_col = f"{point}_outlier"

        x = frame_df[clean_x_col]
        y = frame_df[clean_y_col]
        mad_outlier = rolling_mad_point_outliers(x, y)
        if not mad_outlier.any():
            continue

        frame_df.loc[mad_outlier, outlier_col] = True
        frame_df.loc[mad_outlier, [clean_x_col, clean_y_col]] = np.nan

    for a, b, prefer in [
        ("left_hip", "left_knee", "left_knee"),
        ("left_knee", "left_ankle", "left_ankle"),
        ("right_hip", "right_knee", "right_knee"),
        ("right_knee", "right_ankle", "right_ankle"),
    ]:
        ax = frame_df[f"{a}_clean_x"]
        ay = frame_df[f"{a}_clean_y"]
        bx = frame_df[f"{b}_clean_x"]
        by = frame_df[f"{b}_clean_y"]
        length = np.hypot(ax - bx, ay - by)
        valid = length.dropna()
        if valid.empty:
            continue

        median_length = float(valid.median())
        if median_length <= 0:
            continue

        bad_segment = (length < 0.55 * median_length) | (length > 1.45 * median_length)
        if prefer.endswith("_ankle"):
            bad_segment &= ~frame_df[f"{a}_outlier"].astype(bool)
        if not bad_segment.any():
            continue

        frame_df.loc[bad_segment, f"{prefer}_outlier"] = True
        frame_df.loc[bad_segment, [f"{prefer}_clean_x", f"{prefer}_clean_y"]] = np.nan

    for point in LOWER_BODY_CLEAN_POINTS:
        clean_x_col = f"{point}_clean_x"
        clean_y_col = f"{point}_clean_y"
        interpolated_col = f"{point}_interpolated"
        missing_before = frame_df[clean_x_col].isna() | frame_df[clean_y_col].isna()

        x = frame_df[clean_x_col].interpolate(
            method="linear",
            limit=LOWER_BODY_CLEAN_INTERPOLATE_LIMIT,
            limit_direction="both",
            limit_area="inside",
        )
        y = frame_df[clean_y_col].interpolate(
            method="linear",
            limit=LOWER_BODY_CLEAN_INTERPOLATE_LIMIT,
            limit_direction="both",
            limit_area="inside",
        )
        filled = missing_before & x.notna() & y.notna()
        valid_after_interpolation = x.notna() & y.notna()

        smoothed_x = savitzky_golay_smooth(x)
        smoothed_y = savitzky_golay_smooth(y)
        frame_df[clean_x_col] = smoothed_x.where(valid_after_interpolation)
        frame_df[clean_y_col] = smoothed_y.where(valid_after_interpolation)
        frame_df[interpolated_col] = filled

    for side in ["left", "right"]:
        x = frame_df[f"{side}_ankle_clean_x"]
        y = frame_df[f"{side}_ankle_clean_y"]
        frame_df[f"{side}_ankle_clean_speed"] = np.hypot(x.diff(), y.diff()) * fps_value

    # Clean knee angle for both legs (the prototype only needed the left leg
    # because it assumed a right-arm bowler; the front leg is side-dependent).
    for side in ["left", "right"]:
        clean_angles = []
        for _, row in frame_df.iterrows():
            needed = [
                row[f"{side}_hip_clean_x"],
                row[f"{side}_hip_clean_y"],
                row[f"{side}_knee_clean_x"],
                row[f"{side}_knee_clean_y"],
                row[f"{side}_ankle_clean_x"],
                row[f"{side}_ankle_clean_y"],
            ]
            if pd.isna(needed).any():
                clean_angles.append(np.nan)
                continue

            clean_angles.append(
                joint_angle_deg(
                    [row[f"{side}_hip_clean_x"], row[f"{side}_hip_clean_y"]],
                    [row[f"{side}_knee_clean_x"], row[f"{side}_knee_clean_y"]],
                    [row[f"{side}_ankle_clean_x"], row[f"{side}_ankle_clean_y"]],
                )
            )
        frame_df[f"{side}_knee_angle_clean_deg"] = clean_angles
    return frame_df


def movement_start(speed_series):
    values = speed_series.dropna()
    if values.empty:
        return None

    threshold = max(20.0, float(values.median() + values.std(ddof=0) * 0.5))
    moving = speed_series[speed_series > threshold]
    if moving.empty:
        return None

    return int(moving.index[0])


def first_local_minimum(speed_series, start_idx):
    if start_idx is None:
        return None

    values = speed_series.to_numpy(dtype=float)
    for idx in range(max(1, start_idx + 1), len(values) - 1):
        if np.isnan(values[idx - 1]) or np.isnan(values[idx]) or np.isnan(values[idx + 1]):
            continue
        if values[idx] <= values[idx - 1] and values[idx] <= values[idx + 1]:
            return idx

    return None


def stride_landings(frame_df, back_ankle, front_ankle):
    """Back-foot then front-foot landing frame indices.

    In a delivery stride the back foot (bowling-arm side) lands first, then
    the front foot. `back_ankle`/`front_ankle` are column prefixes like
    "right_ankle". Returns (back_landing_idx, front_landing_idx).
    """
    if frame_df.empty:
        return None, None

    back_speed_col = (
        f"{back_ankle}_clean_speed"
        if f"{back_ankle}_clean_speed" in frame_df and not frame_df[f"{back_ankle}_clean_speed"].dropna().empty
        else f"{back_ankle}_speed"
    )
    front_speed_col = (
        f"{front_ankle}_clean_speed"
        if f"{front_ankle}_clean_speed" in frame_df and not frame_df[f"{front_ankle}_clean_speed"].dropna().empty
        else f"{front_ankle}_speed"
    )
    back_smooth_col = f"{back_speed_col}_smooth"
    front_smooth_col = f"{front_speed_col}_smooth"

    frame_df[back_smooth_col] = smooth_signal(
        frame_df[back_speed_col],
        window=5,
        fill_value=0.0,
    )
    frame_df[front_smooth_col] = smooth_signal(
        frame_df[front_speed_col],
        window=5,
        fill_value=0.0,
    )

    back_start = movement_start(frame_df[back_smooth_col])
    front_start = movement_start(frame_df[front_smooth_col])
    back_landing_idx = first_local_minimum(frame_df[back_smooth_col], back_start)
    front_search_start = max(
        idx for idx in [front_start, back_landing_idx] if idx is not None
    ) if front_start is not None or back_landing_idx is not None else None
    front_landing_idx = first_local_minimum(frame_df[front_smooth_col], front_search_start)
    return back_landing_idx, front_landing_idx


def landing_point(frame_df, landing_idx, ankle):
    """Ankle position at a landing frame, preferring cleaned coordinates."""
    if landing_idx is None:
        return None
    row = frame_df.iloc[landing_idx]
    x_col = f"{ankle}_clean_x" if f"{ankle}_clean_x" in frame_df else f"{ankle}_x"
    y_col = f"{ankle}_clean_y" if f"{ankle}_clean_y" in frame_df else f"{ankle}_y"
    x, y = row[x_col], row[y_col]
    if pd.isna(x) or pd.isna(y):
        return None
    return np.array([float(x), float(y)])


def estimated_release_idx(frame_df, start_idx, wrist_y_col):
    for idx in range(max(1, start_idx + 1), len(frame_df)):
        row = frame_df.iloc[idx]
        prev = frame_df.iloc[idx - 1]
        if pd.isna(row["ball_wrist_distance"]) or pd.isna(prev["ball_wrist_distance"]):
            continue
        if (
            row["ball_wrist_distance"] > BALL_RELEASE_DISTANCE_PX
            and row["ball_wrist_distance"] > prev["ball_wrist_distance"]
        ):
            return idx

    wrist_y = pd.to_numeric(frame_df.loc[start_idx:, wrist_y_col], errors="coerce")
    if wrist_y.dropna().empty:
        return None
    return int(wrist_y.idxmin())


def arm_horizontal_start_idx(frame_df, wrist_y_col):
    required = [
        "bowling_elbow_angle_deg",
        "bowling_elbow_bend_deg",
        "bowling_arm_above_horizontal",
        wrist_y_col,
    ]
    if frame_df.empty or any(frame_df[col].dropna().empty for col in required):
        return None, "required bowling-arm points are missing"

    above = frame_df[frame_df["bowling_arm_above_horizontal"] == True]  # noqa: E712
    if above.empty:
        return None, "arm never reached horizontal"

    return int(above.index[0]), None


def arm_straightness_metrics(frame_df, release_idx, start_idx):
    """Elbow-extension estimate from arm-horizontal to release.

    2D YOLO estimate only — never legal-grade. The 15-degree comparison point
    is the ICC's elbow-extension legality threshold.
    """
    if (
        release_idx is None
        or start_idx is None
        or pd.isna(frame_df.loc[release_idx, "bowling_elbow_angle_deg"])
        or pd.isna(frame_df.loc[start_idx, "bowling_elbow_angle_deg"])
    ):
        return None

    extension_change = float(
        frame_df.loc[release_idx, "bowling_elbow_angle_deg"]
        - frame_df.loc[start_idx, "bowling_elbow_angle_deg"]
    )
    return {
        "min_elbow_angle_deg": float(frame_df["bowling_elbow_angle_deg"].min()),
        "max_elbow_bend_deg": float(frame_df["bowling_elbow_bend_deg"].max()),
        "extension_change_deg": extension_change,
        "note": "2D estimate from phone footage; not an official legality assessment. ICC threshold is 15 deg elbow extension from horizontal to release.",
    }


def front_leg_brace_label(landing_angle, release_angle):
    release_flexion = landing_angle - release_angle
    if landing_angle < 140.0 or release_flexion > 15.0:
        return "collapsing"
    if landing_angle < 155.0 or release_flexion > 5.0:
        return "soft/absorbing"
    return "braced"


def front_leg_brace_metrics(frame_df, front_landing_idx, release_idx, front_side):
    """Front-knee angle at landing vs release, with the brace label."""
    if frame_df.empty or front_landing_idx is None or release_idx is None:
        return None

    angle_col = (
        f"{front_side}_knee_angle_clean_deg"
        if f"{front_side}_knee_angle_clean_deg" in frame_df
        and not frame_df[f"{front_side}_knee_angle_clean_deg"].dropna().empty
        else f"{front_side}_knee_angle_deg"
    )
    if angle_col not in frame_df or frame_df[angle_col].dropna().empty:
        return None

    landing_angle = frame_df.loc[front_landing_idx, angle_col]
    release_angle = frame_df.loc[release_idx, angle_col]
    if pd.isna(landing_angle) or pd.isna(release_angle):
        return None

    landing_angle = float(landing_angle)
    release_angle = float(release_angle)
    return {
        "landing_angle_deg": round(landing_angle, 1),
        "release_angle_deg": round(release_angle, 1),
        "angle_change_deg": round(release_angle - landing_angle, 1),
        "brace_label": front_leg_brace_label(landing_angle, release_angle),
    }
