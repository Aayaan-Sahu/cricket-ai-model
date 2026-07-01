import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO

from utils import PointKalmanTracker, get_visible_keypoint, smooth_signal


VIDEO_IN = "videos/three-short.mp4"
VIDEO_OUT = "bowling_tracked.mp4"
CSV_OUT = "bowling_stride_data.csv"
BALL_MODEL = "best-ball-detector.pt"

HEAD_KPTS = [0, 1, 2, 3, 4]
ARM_KPTS = {
    "left_shoulder": 5,
    "left_elbow": 7,
    "left_wrist": 9,
    "right_shoulder": 6,
    "right_elbow": 8,
    "right_wrist": 10,
}
FOOT_KPTS = {
    "left_ankle": 15,
    "right_ankle": 16,
}
LOWER_BODY_KPTS = {
    "left_hip": 11,
    "left_knee": 13,
    "right_hip": 12,
    "right_knee": 14,
}
KPT_CONF_THRESHOLD = 0.35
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
POINT_COLORS = {
    "head": (0, 255, 0),
    "left_shoulder": (255, 128, 0),
    "left_elbow": (200, 100, 255),
    "left_wrist": (255, 200, 100),
    "right_shoulder": (255, 0, 128),
    "right_elbow": (100, 200, 255),
    "right_wrist": (100, 255, 200),
    "left_ankle": (255, 255, 0),
    "right_ankle": (255, 0, 255),
    "left_hip": (0, 180, 255),
    "left_knee": (0, 220, 220),
    "right_hip": (180, 0, 255),
    "right_knee": (220, 0, 220),
}
ARM_LINES = [
    ("left_shoulder", "left_elbow"),
    ("left_elbow", "left_wrist"),
    ("right_shoulder", "right_elbow"),
    ("right_elbow", "right_wrist"),
]
BALL_COLOR = (0, 0, 255)
BALL_RELEASE_DISTANCE_PX = 35.0


def head_measurement(kpts, box):
    visible_head_points = []
    visible_head_confs = []

    for idx in HEAD_KPTS:
        x, y, conf = kpts[idx]
        if conf > KPT_CONF_THRESHOLD:
            visible_head_points.append([x, y])
            visible_head_confs.append(conf)

    if len(visible_head_points) > 0:
        return (
            np.mean(visible_head_points, axis=0),
            float(np.mean(visible_head_confs)),
            "head_keypoints",
        )

    x1, y1, x2, y2 = box
    return (
        np.array([(x1 + x2) / 2, y1 + 0.08 * (y2 - y1)], dtype=np.float32),
        0.20,
        "bbox_top",
    )


def draw_point(frame, name, xy, label=None, radius=5):
    if xy is None:
        return

    color = POINT_COLORS[name]
    x, y = int(xy[0]), int(xy[1])
    cv2.circle(frame, (x, y), radius, color, -1)
    cv2.putText(
        frame,
        label or name,
        (x + 7, y - 7),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        color,
        1,
    )


def draw_line(frame, a, b):
    if a is None or b is None:
        return

    cv2.line(
        frame,
        (int(a[0]), int(a[1])),
        (int(b[0]), int(b[1])),
        (255, 255, 255),
        2,
    )


def detect_best_ball_box(frame):
    result = ball_model.predict(
        source=frame,
        conf=0.25,
        imgsz=960,
        verbose=False,
    )[0]
    boxes = result.boxes

    if boxes is None or len(boxes) == 0:
        return None

    best_idx = int(np.argmax(boxes.conf.cpu().numpy()))
    x1, y1, x2, y2 = boxes.xyxy[best_idx].cpu().numpy()
    conf = float(boxes.conf[best_idx].item())
    return {
        "x1": float(x1),
        "y1": float(y1),
        "x2": float(x2),
        "y2": float(y2),
        "x": float((x1 + x2) / 2),
        "y": float((y1 + y2) / 2),
        "conf": conf,
    }


def draw_ball_box(frame, ball_box):
    if ball_box is None:
        return

    pt1 = (int(ball_box["x1"]), int(ball_box["y1"]))
    pt2 = (int(ball_box["x2"]), int(ball_box["y2"]))

    cv2.rectangle(frame, pt1, pt2, BALL_COLOR, 2)
    cv2.putText(
        frame,
        f"ball {ball_box['conf']:.2f}",
        (pt1[0], max(15, pt1[1] - 7)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        BALL_COLOR,
        1,
    )


def joint_angle_deg(a, b, c):
    if a is None or b is None or c is None:
        return None

    ba = np.array(a, dtype=float) - np.array(b, dtype=float)
    bc = np.array(c, dtype=float) - np.array(b, dtype=float)
    denom = np.linalg.norm(ba) * np.linalg.norm(bc)
    if denom == 0:
        return None

    cosine = np.clip(np.dot(ba, bc) / denom, -1.0, 1.0)
    return float(np.degrees(np.arccos(cosine)))


def right_arm_metrics(tracked_arms):
    shoulder = tracked_arms["right_shoulder"]
    elbow = tracked_arms["right_elbow"]
    wrist = tracked_arms["right_wrist"]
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
        "right_elbow_angle_deg": elbow_angle,
        "right_elbow_bend_deg": None if elbow_angle is None else 180.0 - elbow_angle,
        "right_arm_angle_from_vertical_deg": arm_angle,
        "right_arm_above_horizontal": above_horizontal,
    }


def point_speed(current_xy, previous_xy):
    if current_xy is None or previous_xy is None:
        return None

    return float(np.linalg.norm(current_xy - previous_xy) * fps)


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

    clean_angles = []
    for _, row in frame_df.iterrows():
        needed = [
            row["left_hip_clean_x"],
            row["left_hip_clean_y"],
            row["left_knee_clean_x"],
            row["left_knee_clean_y"],
            row["left_ankle_clean_x"],
            row["left_ankle_clean_y"],
        ]
        if pd.isna(needed).any():
            clean_angles.append(np.nan)
            continue

        clean_angles.append(
            joint_angle_deg(
                [row["left_hip_clean_x"], row["left_hip_clean_y"]],
                [row["left_knee_clean_x"], row["left_knee_clean_y"]],
                [row["left_ankle_clean_x"], row["left_ankle_clean_y"]],
            )
        )
    frame_df["left_knee_angle_clean_deg"] = clean_angles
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


def stride_landings(frame_df):
    if frame_df.empty:
        return None, None

    right_speed_col = (
        "right_ankle_clean_speed"
        if "right_ankle_clean_speed" in frame_df and not frame_df["right_ankle_clean_speed"].dropna().empty
        else "right_ankle_speed"
    )
    left_speed_col = (
        "left_ankle_clean_speed"
        if "left_ankle_clean_speed" in frame_df and not frame_df["left_ankle_clean_speed"].dropna().empty
        else "left_ankle_speed"
    )
    right_smooth_col = f"{right_speed_col}_smooth"
    left_smooth_col = f"{left_speed_col}_smooth"

    frame_df[right_smooth_col] = smooth_signal(
        frame_df[right_speed_col],
        window=5,
        fill_value=0.0,
    )
    frame_df[left_smooth_col] = smooth_signal(
        frame_df[left_speed_col],
        window=5,
        fill_value=0.0,
    )

    right_start = movement_start(frame_df[right_smooth_col])
    left_start = movement_start(frame_df[left_smooth_col])
    right_landing_idx = first_local_minimum(frame_df[right_smooth_col], right_start)
    left_search_start = max(
        idx for idx in [left_start, right_landing_idx] if idx is not None
    ) if left_start is not None or right_landing_idx is not None else None
    left_landing_idx = first_local_minimum(frame_df[left_smooth_col], left_search_start)
    return right_landing_idx, left_landing_idx


def print_stride_report(frame_df, right_landing_idx, left_landing_idx):
    if frame_df.empty:
        print("Could not calculate stride: no frame data.")
        return
    if right_landing_idx is None or left_landing_idx is None:
        print("Could not calculate stride: no clear ankle landing events found.")
        return

    right_landing = frame_df.iloc[right_landing_idx]
    left_landing = frame_df.iloc[left_landing_idx]
    right_x_col = "right_ankle_clean_x" if "right_ankle_clean_x" in frame_df else "right_ankle_x"
    right_y_col = "right_ankle_clean_y" if "right_ankle_clean_y" in frame_df else "right_ankle_y"
    left_x_col = "left_ankle_clean_x" if "left_ankle_clean_x" in frame_df else "left_ankle_x"
    left_y_col = "left_ankle_clean_y" if "left_ankle_clean_y" in frame_df else "left_ankle_y"
    needed = [
        right_landing[right_x_col],
        right_landing[right_y_col],
        left_landing[left_x_col],
        left_landing[left_y_col],
    ]
    if pd.isna(needed).any():
        print("Could not calculate stride: landing ankle positions are missing.")
        return

    right_xy = np.array([right_landing[right_x_col], right_landing[right_y_col]])
    left_xy = np.array([left_landing[left_x_col], left_landing[left_y_col]])
    stride_length = float(np.linalg.norm(left_xy - right_xy))
    stride_time = float((left_landing["frame"] - right_landing["frame"]) / fps)

    print(
        f"Right landing: frame {int(right_landing['frame'])}, "
        f"time {right_landing['time_sec']:.2f}s"
    )
    print(
        f"Left landing: frame {int(left_landing['frame'])}, "
        f"time {left_landing['time_sec']:.2f}s"
    )
    print(f"Stride length: {stride_length:.1f} px")
    print(f"Stride time: {stride_time:.2f}s")


def estimated_release_idx(frame_df, start_idx):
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

    wrist_y = pd.to_numeric(frame_df.loc[start_idx:, "right_wrist_y"], errors="coerce")
    if wrist_y.dropna().empty:
        return None
    return int(wrist_y.idxmin())


def arm_horizontal_start_idx(frame_df):
    required = [
        "right_elbow_angle_deg",
        "right_elbow_bend_deg",
        "right_arm_above_horizontal",
        "right_wrist_y",
    ]
    if frame_df.empty or any(frame_df[col].dropna().empty for col in required):
        return None, "required right-arm points are missing"

    above = frame_df[frame_df["right_arm_above_horizontal"] == True]
    if above.empty:
        return None, "arm never reached horizontal"

    return int(above.index[0]), None


def print_arm_straightness_report(frame_df):
    start_idx, error = arm_horizontal_start_idx(frame_df)
    if error is not None:
        print(f"Could not calculate arm straightness: {error}.")
        return

    min_elbow_angle = float(frame_df["right_elbow_angle_deg"].min())
    max_elbow_bend = float(frame_df["right_elbow_bend_deg"].max())
    release_idx = estimated_release_idx(frame_df, start_idx)
    if release_idx is None or pd.isna(frame_df.loc[release_idx, "right_elbow_angle_deg"]):
        print("Could not calculate arm straightness: estimated release frame is missing.")
        return

    frame_df["estimated_release_frame"] = int(frame_df.loc[release_idx, "frame"])
    extension_change = float(
        frame_df.loc[release_idx, "right_elbow_angle_deg"]
        - frame_df.loc[start_idx, "right_elbow_angle_deg"]
    )
    abs_extension = abs(extension_change)
    zone = (
        "good coaching estimate"
        if abs_extension <= 10.0
        else "watch zone"
        if abs_extension <= 15.0
        else "possible issue, not an official illegal-action call"
    )

    print(f"Minimum right elbow angle: {min_elbow_angle:.1f} deg")
    print(f"Maximum right elbow bend: {max_elbow_bend:.1f} deg")
    print(
        f"Estimated release frame: {int(frame_df.loc[release_idx, 'frame'])}, "
        f"time {frame_df.loc[release_idx, 'time_sec']:.2f}s"
    )
    print(
        "Estimated elbow extension change from horizontal to release: "
        f"{extension_change:.1f} deg ({zone})"
    )
    print("ICC legality threshold is 15 deg elbow extension from horizontal to release.")
    print("2D YOLO estimate only; not legal-grade.")


def front_leg_brace_label(landing_angle, release_angle):
    release_flexion = landing_angle - release_angle
    if landing_angle < 140.0 or release_flexion > 15.0:
        return "collapsing"
    if landing_angle < 155.0 or release_flexion > 5.0:
        return "soft/absorbing"
    return "braced"


def print_front_leg_brace_report(frame_df, left_landing_idx):
    for column in [
        "left_landing_frame",
        "front_knee_landing_angle_deg",
        "front_knee_release_angle_deg",
        "front_knee_angle_change_deg",
        "front_knee_brace_label",
    ]:
        frame_df[column] = None

    try:
        if frame_df.empty:
            print("Could not calculate front-leg brace: no frame data.")
            return
        if left_landing_idx is None:
            print("Could not calculate front-leg brace: front-foot landing is missing.")
            return
        angle_col = (
            "left_knee_angle_clean_deg"
            if "left_knee_angle_clean_deg" in frame_df
            and not frame_df["left_knee_angle_clean_deg"].dropna().empty
            else "left_knee_angle_deg"
        )
        if frame_df[angle_col].dropna().empty:
            print("Could not calculate front-leg brace: left hip/knee/ankle angle data is missing.")
            return

        start_idx, error = arm_horizontal_start_idx(frame_df)
        if error is not None:
            print(f"Could not calculate front-leg brace: {error}.")
            return

        release_idx = estimated_release_idx(frame_df, start_idx)
        if release_idx is None:
            print("Could not calculate front-leg brace: estimated release frame is missing.")
            return

        landing_angle = frame_df.loc[left_landing_idx, angle_col]
        release_angle = frame_df.loc[release_idx, angle_col]
        if pd.isna(landing_angle) or pd.isna(release_angle):
            print("Could not calculate front-leg brace: knee angle is missing at landing or release.")
            return

        landing_angle = float(landing_angle)
        release_angle = float(release_angle)
        angle_change = release_angle - landing_angle
        label = front_leg_brace_label(landing_angle, release_angle)
        landing = frame_df.loc[left_landing_idx]
        release = frame_df.loc[release_idx]

        frame_df["left_landing_frame"] = int(landing["frame"])
        frame_df["front_knee_landing_angle_deg"] = landing_angle
        frame_df["front_knee_release_angle_deg"] = release_angle
        frame_df["front_knee_angle_change_deg"] = angle_change
        frame_df["front_knee_brace_label"] = label

        print(
            f"Front-foot landing: frame {int(landing['frame'])}, "
            f"time {landing['time_sec']:.2f}s"
        )
        print(
            f"Front-knee angle at landing: {landing_angle:.1f} deg"
        )
        print(
            f"Front-knee angle at estimated release: {release_angle:.1f} deg "
            f"(frame {int(release['frame'])}, time {release['time_sec']:.2f}s)"
        )
        print(f"Front-knee angle change from landing to release: {angle_change:.1f} deg")
        print(f"Front-leg brace label: {label}")
    finally:
        print("2D YOLO estimate only; not biomechanical-lab grade.")


def row_point(row, point, clean=False):
    suffix = "_clean" if clean else ""
    x = row.get(f"{point}{suffix}_x")
    y = row.get(f"{point}{suffix}_y")
    if pd.isna(x) or pd.isna(y):
        return None
    return np.array([float(x), float(y)])


def row_ball_box(row):
    needed = [
        row.get("ball_box_x1"),
        row.get("ball_box_y1"),
        row.get("ball_box_x2"),
        row.get("ball_box_y2"),
        row.get("ball_conf"),
    ]
    if pd.isna(needed).any():
        return None
    return {
        "x1": float(row["ball_box_x1"]),
        "y1": float(row["ball_box_y1"]),
        "x2": float(row["ball_box_x2"]),
        "y2": float(row["ball_box_y2"]),
        "conf": float(row["ball_conf"]),
    }


def render_annotated_video(frame_df):
    cap = cv2.VideoCapture(VIDEO_IN)
    if not cap.isOpened():
        raise SystemExit(f"Could not open input video for rendering: {VIDEO_IN}")

    writer = cv2.VideoWriter(
        VIDEO_OUT,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (w, h),
    )
    if not writer.isOpened():
        cap.release()
        raise SystemExit(f"Could not open output video: {VIDEO_OUT}")

    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        if frame_idx < len(frame_df):
            row = frame_df.iloc[frame_idx]
            arm_points = {key: row_point(row, key) for key in ARM_KPTS}
            for a_key, b_key in ARM_LINES:
                draw_line(frame, arm_points[a_key], arm_points[b_key])
            for key, xy in arm_points.items():
                draw_point(frame, key, xy)

            for key in LOWER_BODY_CLEAN_POINTS:
                radius = 4 if bool(row.get(f"{key}_interpolated", False)) else 5
                draw_point(frame, key, row_point(row, key, clean=True), radius=radius)

            draw_point(
                frame,
                "head",
                row_point(row, "head"),
                label=row.get("head_method", "head"),
                radius=8,
            )
            draw_ball_box(frame, row_ball_box(row))

        writer.write(frame)
        frame_idx += 1

    cap.release()
    writer.release()


def _demo_clean_pose_outlier_check():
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

    demo_df = clean_lower_body_pose(pd.DataFrame(rows), fps_value=30.0)
    assert bool(demo_df.loc[2, "left_knee_outlier"])
    assert bool(demo_df.loc[2, "left_knee_interpolated"])
    assert abs(float(demo_df.loc[2, "left_knee_clean_y"]) - 12.0) < 1.0
    assert not pd.isna(demo_df.loc[2, "left_knee_angle_clean_deg"])


if __name__ == "__main__":
    _demo_clean_pose_outlier_check()


pose_model = YOLO("yolo26n-pose.pt")
ball_model = YOLO(BALL_MODEL)

cap = cv2.VideoCapture(VIDEO_IN)
if not cap.isOpened():
    raise SystemExit(f"Could not open input video: {VIDEO_IN}")

fps = cap.get(cv2.CAP_PROP_FPS)
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
cap.release()

if fps is None or fps <= 1:
    fps = 30.0

head_tracker = PointKalmanTracker(
    fps=fps,
    process_noise=45.0,
    measurement_noise=90.0,
    frame_size=(w, h),
)
arm_trackers = {
    key: PointKalmanTracker(
        fps=fps,
        process_noise=80.0,
        measurement_noise=90.0,
        frame_size=(w, h),
    )
    for key in ARM_KPTS
}
foot_trackers = {
    key: PointKalmanTracker(
        fps=fps,
        process_noise=80.0,
        measurement_noise=90.0,
        frame_size=(w, h),
    )
    for key in FOOT_KPTS
}
lower_body_trackers = {
    key: PointKalmanTracker(
        fps=fps,
        process_noise=80.0,
        measurement_noise=90.0,
        frame_size=(w, h),
    )
    for key in LOWER_BODY_KPTS
}

rows = []
frame_idx = 0
previous_feet = {key: None for key in FOOT_KPTS}

for result in pose_model.predict(
    source=VIDEO_IN,
    stream=True,
    verbose=False,
):
    frame = result.orig_img
    head_xy = None
    head_conf = 0.0
    head_method = "none"
    arm_points = {
        key: {"xy": None, "conf": 0.0}
        for key in ARM_KPTS
    }
    foot_points = {
        key: {"xy": None, "conf": 0.0}
        for key in FOOT_KPTS
    }
    lower_body_points = {
        key: {"xy": None, "conf": 0.0}
        for key in LOWER_BODY_KPTS
    }

    if result.keypoints is not None and result.boxes is not None:
        boxes = result.boxes.xyxy.cpu().numpy()
        keypoints = result.keypoints.data.cpu().numpy()

        if len(boxes) > 0:
            areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
            person_idx = int(np.argmax(areas))
            kpts = keypoints[person_idx]
            box = boxes[person_idx]

            head_xy, head_conf, head_method = head_measurement(kpts, box)

            for key, kpt_idx in ARM_KPTS.items():
                xy, conf = get_visible_keypoint(kpts, kpt_idx, KPT_CONF_THRESHOLD)
                arm_points[key] = {"xy": xy, "conf": conf}

            for key, kpt_idx in FOOT_KPTS.items():
                xy, conf = get_visible_keypoint(kpts, kpt_idx, KPT_CONF_THRESHOLD)
                foot_points[key] = {"xy": xy, "conf": conf}

            for key, kpt_idx in LOWER_BODY_KPTS.items():
                xy, conf = get_visible_keypoint(kpts, kpt_idx, KPT_CONF_THRESHOLD)
                lower_body_points[key] = {"xy": xy, "conf": conf}

    tracked_head, kalman_method = head_tracker.update(
        measurement_xy=head_xy,
        measurement_conf=head_conf,
    )
    tracked_arms = {}

    for key, point_data in arm_points.items():
        tracked_xy, _ = arm_trackers[key].update(
            measurement_xy=point_data["xy"],
            measurement_conf=point_data["conf"],
        )
        tracked_arms[key] = tracked_xy

    tracked_feet = {}
    for key, point_data in foot_points.items():
        tracked_xy, _ = foot_trackers[key].update(
            measurement_xy=point_data["xy"],
            measurement_conf=point_data["conf"],
        )
        tracked_feet[key] = tracked_xy

    tracked_lower_body = {}
    for key, point_data in lower_body_points.items():
        tracked_xy, _ = lower_body_trackers[key].update(
            measurement_xy=point_data["xy"],
            measurement_conf=point_data["conf"],
        )
        tracked_lower_body[key] = tracked_xy

    ball_box = detect_best_ball_box(frame)
    metrics = right_arm_metrics(tracked_arms)
    left_knee_angle = joint_angle_deg(
        tracked_lower_body["left_hip"],
        tracked_lower_body["left_knee"],
        tracked_feet["left_ankle"],
    )

    row = {
        "frame": frame_idx,
        "time_sec": frame_idx / fps,
        **metrics,
        "head_x": None if tracked_head is None else float(tracked_head[0]),
        "head_y": None if tracked_head is None else float(tracked_head[1]),
        "head_conf": float(head_conf),
        "head_method": head_method,
        "head_kalman_method": kalman_method,
        "ball_x": None if ball_box is None else ball_box["x"],
        "ball_y": None if ball_box is None else ball_box["y"],
        "ball_conf": None if ball_box is None else ball_box["conf"],
        "ball_box_x1": None if ball_box is None else ball_box["x1"],
        "ball_box_y1": None if ball_box is None else ball_box["y1"],
        "ball_box_x2": None if ball_box is None else ball_box["x2"],
        "ball_box_y2": None if ball_box is None else ball_box["y2"],
    }
    for key in ARM_KPTS:
        xy = tracked_arms[key]
        row[f"{key}_x"] = None if xy is None else float(xy[0])
        row[f"{key}_y"] = None if xy is None else float(xy[1])
        row[f"{key}_conf"] = float(arm_points[key]["conf"])

    for key in ["left_hip", "left_knee", "right_hip", "right_knee"]:
        xy = tracked_lower_body[key]
        row[f"{key}_x"] = None if xy is None else float(xy[0])
        row[f"{key}_y"] = None if xy is None else float(xy[1])
        row[f"{key}_conf"] = float(lower_body_points[key]["conf"])

    row["left_knee_angle_deg"] = left_knee_angle

    wrist = tracked_arms["right_wrist"]
    row["ball_wrist_distance"] = (
        None
        if wrist is None or ball_box is None
        else float(np.linalg.norm(np.array([ball_box["x"], ball_box["y"]]) - np.array(wrist, dtype=float)))
    )
    for key in ["right_ankle", "left_ankle"]:
        xy = tracked_feet[key]
        row[f"{key}_x"] = None if xy is None else float(xy[0])
        row[f"{key}_y"] = None if xy is None else float(xy[1])
        row[f"{key}_conf"] = float(foot_points[key]["conf"])
        row[f"{key}_speed"] = point_speed(xy, previous_feet[key])
        previous_feet[key] = None if xy is None else np.array(xy, dtype=np.float32)
    rows.append(row)
    frame_idx += 1

frame_df = pd.DataFrame(rows)
frame_df = clean_lower_body_pose(frame_df, fps)
frame_df["estimated_release_frame"] = None
right_landing_idx, left_landing_idx = stride_landings(frame_df)
print_stride_report(frame_df, right_landing_idx, left_landing_idx)
print_arm_straightness_report(frame_df)
print_front_leg_brace_report(frame_df, left_landing_idx)
frame_df.to_csv(CSV_OUT, index=False)
render_annotated_video(frame_df)

print(f"Saved video: {VIDEO_OUT}")
print(f"Saved CSV: {CSV_OUT}")
