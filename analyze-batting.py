from ultralytics import YOLO
import cv2
import os
import pandas as pd
import numpy as np

from utils import PointKalmanTracker, get_visible_keypoint, smooth_signal


def finite_float(value):
    if value is None or pd.isna(value):
        return None

    value = float(value)
    if not np.isfinite(value):
        return None

    return value


def median_value(df, column):
    if column not in df:
        return None

    values = pd.to_numeric(df[column], errors="coerce").dropna()
    if len(values) == 0:
        return None

    return finite_float(values.median())


def metric_value(df, idx, column):
    if column not in df or idx < 0 or idx >= len(df):
        return None

    values = pd.to_numeric(df[column], errors="coerce")
    return finite_float(values.iloc[idx])


def format_metric(value):
    value = finite_float(value)
    return "None" if value is None else f"{value:.3f}"


def format_bool(value):
    return "unknown" if value is None else str(bool(value))


def shot_window(df, event, fps):
    swing_start = max(0, int(event["swing_start"]))
    swing_peak = min(len(df) - 1, max(0, int(event["swing_peak"])))
    swing_end = min(len(df) - 1, max(0, int(event["swing_end"])))

    trigger_start = event.get("trigger_start")
    trigger_end = event.get("trigger_end")
    if trigger_start is None:
        trigger_start = max(0, swing_start - int(round(0.5 * fps)))
    if trigger_end is None:
        trigger_end = max(trigger_start, swing_start - 1)

    trigger_start = max(0, int(trigger_start))
    trigger_end = min(len(df) - 1, max(trigger_start, int(trigger_end)))
    setup_start = max(0, trigger_start - int(round(0.5 * fps)))
    setup_end = max(setup_start, trigger_start)

    return {
        "setup": (setup_start, setup_end),
        "trigger": (trigger_start, trigger_end),
        "swing": (swing_start, swing_end),
        "contact": swing_peak,
    }


def point_at(df, idx, x_col, y_col):
    x = metric_value(df, idx, x_col)
    y = metric_value(df, idx, y_col)
    if x is None or y is None:
        return None
    return np.array([x, y], dtype=float)


def median_point(df, window, x_col, y_col):
    start, end = window
    if len(df) == 0:
        return None
    subset = df.iloc[max(0, start):min(len(df) - 1, end) + 1]
    x = median_value(subset, x_col)
    y = median_value(subset, y_col)
    if x is None or y is None:
        return None
    return np.array([x, y], dtype=float)


def safe_ratio(numerator, denominator):
    numerator = finite_float(numerator)
    denominator = finite_float(denominator)
    if numerator is None or denominator is None or denominator <= 0:
        return None
    return numerator / denominator


def cv(values):
    values = [finite_float(value) for value in values]
    values = [value for value in values if value is not None]
    if len(values) == 0:
        return None
    mean = float(np.mean(values))
    if abs(mean) < 1e-9:
        return None
    return float(np.std(values, ddof=0) / abs(mean))


def score_label(value, good, ok, lower_is_better=True):
    value = finite_float(value)
    if value is None:
        return "unknown"
    if lower_is_better:
        if value < good:
            return "good"
        if value < ok:
            return "ok"
    else:
        if value > good:
            return "good"
        if value > ok:
            return "ok"
    return "needs work"


def head_metrics_for_event(df, event, fps):
    metrics = dict.fromkeys((
        "setup_head_x",
        "setup_head_y",
        "setup_stance_width",
        "max_head_movement",
        "head_stability",
        "head_front_knee_dx",
        "head_over_knee_score",
        "head_vs_hip_lead_setup",
        "head_vs_hip_lead_contact",
        "head_vs_hip_lead_change",
    ))
    if len(df) == 0:
        return metrics

    swing_start = int(event["swing_start"])
    swing_end = int(event["swing_end"])
    contact_idx = int(event["swing_peak"])

    setup_start = event.get("trigger_start")
    if setup_start is None:
        setup_start = max(0, swing_start - int(round(0.5 * fps)))

    setup_start = max(0, int(setup_start))
    setup_end = min(len(df) - 1, swing_start)
    swing_start = max(0, swing_start)
    swing_end = min(len(df) - 1, swing_end)

    setup_window = df.iloc[setup_start:setup_end + 1]
    swing_window = df.iloc[swing_start:swing_end + 1]

    setup_head_x = median_value(setup_window, "tracked_head_x")
    setup_head_y = median_value(setup_window, "tracked_head_y")
    setup_stance_width = median_value(setup_window, "stance_width")

    metrics["setup_head_x"] = setup_head_x
    metrics["setup_head_y"] = setup_head_y
    metrics["setup_stance_width"] = setup_stance_width

    if (
        setup_head_x is not None
        and setup_head_y is not None
        and setup_stance_width
        and setup_stance_width > 0
        and "tracked_head_x" in swing_window
        and "tracked_head_y" in swing_window
    ):
        head_x = pd.to_numeric(swing_window["tracked_head_x"], errors="coerce")
        head_y = pd.to_numeric(swing_window["tracked_head_y"], errors="coerce")
        displacement = np.sqrt((head_x - setup_head_x) ** 2 + (head_y - setup_head_y) ** 2)
        displacement = (displacement / setup_stance_width).dropna()
        if len(displacement) > 0:
            metrics["max_head_movement"] = finite_float(displacement.max())
            metrics["head_stability"] = finite_float(displacement.std(ddof=0))

    contact_head_x = metric_value(df, contact_idx, "tracked_head_x")
    contact_knee_x = metric_value(df, contact_idx, "front_knee_x")
    contact_hip_x = metric_value(df, contact_idx, "hip_midpoint_x")
    contact_stance_width = metric_value(df, contact_idx, "stance_width")

    if contact_head_x is not None and contact_knee_x is not None:
        metrics["head_front_knee_dx"] = contact_head_x - contact_knee_x
        if contact_stance_width and contact_stance_width > 0:
            metrics["head_over_knee_score"] = abs(contact_head_x - contact_knee_x) / contact_stance_width

    setup_hip_x = median_value(setup_window, "hip_midpoint_x")
    if setup_head_x is not None and setup_hip_x is not None:
        metrics["head_vs_hip_lead_setup"] = setup_head_x - setup_hip_x

    if contact_head_x is not None and contact_hip_x is not None:
        metrics["head_vs_hip_lead_contact"] = contact_head_x - contact_hip_x

    if metrics["head_vs_hip_lead_setup"] is not None and metrics["head_vs_hip_lead_contact"] is not None:
        metrics["head_vs_hip_lead_change"] = (
            metrics["head_vs_hip_lead_contact"] - metrics["head_vs_hip_lead_setup"]
        )

    return metrics


def batting_metrics_for_event(df, event, fps):
    metrics = head_metrics_for_event(df, event, fps)
    metrics.update(dict.fromkeys((
        "trigger_duration_sec",
        "trigger_to_swing_gap_sec",
        "trigger_energy_area",
        "trigger_energy_peak",
        "stride_length_norm",
        "stride_dx_norm",
        "stride_dy_norm",
        "stride_angle_deg",
        "head_inside_base",
        "hip_inside_base",
        "head_base_offset_norm",
        "hip_base_offset_norm",
        "backlift_height_norm",
        "swing_straightness_mean",
        "swing_straightness_max",
        "setup_shoulder_width",
        "stance_to_shoulder_ratio",
        "balance_label",
        "swing_label",
    )))
    if len(df) == 0:
        return metrics

    windows = shot_window(df, event, fps)
    setup = windows["setup"]
    trigger_start, trigger_end = windows["trigger"]
    swing_start, swing_end = windows["swing"]
    contact_idx = windows["contact"]

    metrics["trigger_duration_sec"] = (trigger_end - trigger_start + 1) / fps
    metrics["trigger_to_swing_gap_sec"] = (swing_start - trigger_end) / fps
    if "trigger_energy" in df:
        trigger_energy = pd.to_numeric(df["trigger_energy"].iloc[trigger_start:trigger_end + 1], errors="coerce").dropna()
        if len(trigger_energy) > 0:
            metrics["trigger_energy_area"] = finite_float(trigger_energy.sum() / fps)
            metrics["trigger_energy_peak"] = finite_float(trigger_energy.max())

    setup_front_foot = median_point(df, setup, "front_foot_x", "front_foot_y")
    contact_front_foot = point_at(df, contact_idx, "front_foot_x", "front_foot_y")
    setup_stance_width = metrics["setup_stance_width"]
    if setup_front_foot is not None and contact_front_foot is not None and setup_stance_width:
        stride = contact_front_foot - setup_front_foot
        metrics["stride_length_norm"] = safe_ratio(np.linalg.norm(stride), setup_stance_width)
        metrics["stride_dx_norm"] = safe_ratio(stride[0], setup_stance_width)
        metrics["stride_dy_norm"] = safe_ratio(stride[1], setup_stance_width)
        metrics["stride_angle_deg"] = finite_float(np.degrees(np.arctan2(stride[1], stride[0])))

    front_foot = point_at(df, contact_idx, "front_foot_x", "front_foot_y")
    back_foot = point_at(df, contact_idx, "back_foot_x", "back_foot_y")
    contact_head = point_at(df, contact_idx, "tracked_head_x", "tracked_head_y")
    contact_hip = point_at(df, contact_idx, "hip_midpoint_x", "hip_midpoint_y")
    contact_stance_width = metric_value(df, contact_idx, "stance_width")
    if front_foot is not None and back_foot is not None and contact_stance_width:
        base_min = min(front_foot[0], back_foot[0])
        base_max = max(front_foot[0], back_foot[0])
        foot_mid_x = (front_foot[0] + back_foot[0]) / 2.0
        if contact_head is not None:
            metrics["head_inside_base"] = bool(base_min <= contact_head[0] <= base_max)
            metrics["head_base_offset_norm"] = safe_ratio(abs(contact_head[0] - foot_mid_x), contact_stance_width)
        if contact_hip is not None:
            metrics["hip_inside_base"] = bool(base_min <= contact_hip[0] <= base_max)
            metrics["hip_base_offset_norm"] = safe_ratio(abs(contact_hip[0] - foot_mid_x), contact_stance_width)

    if setup_stance_width:
        search = df.iloc[trigger_start:contact_idx + 1]
        if "bat_tip_y" in search and not pd.to_numeric(search["bat_tip_y"], errors="coerce").dropna().empty:
            top_idx = int(pd.to_numeric(search["bat_tip_y"], errors="coerce").idxmin())
            bat_tip_top = point_at(df, top_idx, "bat_tip_x", "bat_tip_y")
            hand_top = point_at(df, top_idx, "hand_midpoint_x", "hand_midpoint_y")
            if bat_tip_top is not None and hand_top is not None:
                metrics["backlift_height_norm"] = safe_ratio(abs(hand_top[1] - bat_tip_top[1]), setup_stance_width)

            bat_points = []
            for idx in range(top_idx, contact_idx + 1):
                point = point_at(df, idx, "bat_tip_x", "bat_tip_y")
                if point is not None:
                    bat_points.append(point)

            if len(bat_points) >= 3:
                start = bat_points[0]
                end = bat_points[-1]
                line = end - start
                line_len = float(np.linalg.norm(line))
                if line_len > 1e-9:
                    deviations = [
                        abs(line[0] * (point[1] - start[1]) - line[1] * (point[0] - start[0])) / line_len / setup_stance_width
                        for point in bat_points
                    ]
                    metrics["swing_straightness_mean"] = finite_float(np.mean(deviations))
                    metrics["swing_straightness_max"] = finite_float(np.max(deviations))

    setup_shoulder_width = None
    left_shoulder = median_point(df, setup, "left_shoulder_x", "left_shoulder_y")
    right_shoulder = median_point(df, setup, "right_shoulder_x", "right_shoulder_y")
    if left_shoulder is not None and right_shoulder is not None:
        setup_shoulder_width = finite_float(np.linalg.norm(left_shoulder - right_shoulder))
    metrics["setup_shoulder_width"] = setup_shoulder_width
    metrics["stance_to_shoulder_ratio"] = safe_ratio(setup_stance_width, setup_shoulder_width)

    head_ok = metrics["head_inside_base"] is True and finite_float(metrics["head_base_offset_norm"]) is not None
    hip_ok = metrics["hip_inside_base"] is True and finite_float(metrics["hip_base_offset_norm"]) is not None
    if head_ok and hip_ok:
        worst_offset = max(metrics["head_base_offset_norm"], metrics["hip_base_offset_norm"])
        metrics["balance_label"] = score_label(worst_offset, 0.25, 0.40)
    else:
        metrics["balance_label"] = "needs work" if metrics["head_inside_base"] is False or metrics["hip_inside_base"] is False else "unknown"
    metrics["swing_label"] = score_label(metrics["swing_straightness_mean"], 0.10, 0.20)

    return metrics


def batting_consistency_report(metrics):
    return {
        "trigger_duration_cv": cv(metric["trigger_duration_sec"] for metric in metrics),
        "trigger_gap_cv": cv(metric["trigger_to_swing_gap_sec"] for metric in metrics),
        "trigger_energy_area_cv": cv(metric["trigger_energy_area"] for metric in metrics),
        "trigger_energy_peak_cv": cv(metric["trigger_energy_peak"] for metric in metrics),
        "stride_length_cv": cv(metric["stride_length_norm"] for metric in metrics),
        "stride_dx_cv": cv(metric["stride_dx_norm"] for metric in metrics),
        "stride_dy_cv": cv(metric["stride_dy_norm"] for metric in metrics),
        "backlift_height_cv": cv(metric["backlift_height_norm"] for metric in metrics),
        "swing_straightness_mean_cv": cv(metric["swing_straightness_mean"] for metric in metrics),
        "stance_ratio_cv": cv(metric["stance_to_shoulder_ratio"] for metric in metrics),
    }


VIDEO_IN = "videos/two-short.mp4"
VIDEO_OUT = "head_and_bat_tracked.mp4"
CSV_OUT = "head_and_bat_positions.csv"
DEBUG_TRIGGER = False

pose_model = YOLO("yolo26n-pose.pt")
bat_model = YOLO("best-bat-detector.pt")

cap = cv2.VideoCapture(VIDEO_IN)
fps = cap.get(cv2.CAP_PROP_FPS)
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
cap.release()

if fps is None or fps <= 1:
    fps = 30.0

writer = cv2.VideoWriter(VIDEO_OUT, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

rows = []

# YOLO COCO pose keypoints:
# 0 nose, 1 left eye, 2 right eye, 3 left ear, 4 right ear
HEAD_KPTS = [0, 1, 2, 3, 4]
KPT_CONF_THRESHOLD = 0.35
BODY_KPTS = {
    "left_shoulder": 5,
    "right_shoulder": 6,
    "left_elbow": 7,
    "right_elbow": 8,
    "left_wrist": 9,
    "right_wrist": 10,
    "left_hip": 11,
    "right_hip": 12,
    "left_knee": 13,
    "right_knee": 14,
    "left_ankle": 15,
    "right_ankle": 16,
}
FRONT_KNEE_KEY = "left_knee"
FRONT_FOOT_KEY = "left_ankle"
BACK_FOOT_KEY = "right_ankle"
BAT_TARGET_CLASSES = ["bat-tip", "cricket-bat"]
BAT_COLORS = {
    "bat-tip": (0, 0, 255),
    "cricket-bat": (0, 255, 255),
}
POINT_COLORS = {
    "left_shoulder": (255, 128, 0),
    "right_shoulder": (255, 0, 128),
    "left_elbow": (200, 100, 255),
    "right_elbow": (100, 200, 255),
    "left_wrist": (255, 200, 100),
    "right_wrist": (100, 255, 200),
    "left_hip": (128, 255, 0),
    "right_hip": (0, 255, 128),
    "left_knee": (128, 0, 255),
    "right_knee": (0, 128, 255),
    "left_ankle": (255, 255, 0),
    "right_ankle": (255, 0, 255),
    "shoulder_midpoint": (255, 255, 255),
    "hip_midpoint": (180, 180, 180),
    "hand_midpoint": (255, 255, 255),
}


def detection_center(detections, idx):
    if hasattr(detections, "xywhr") and detections.xywhr is not None:
        xywhr = detections.xywhr.cpu().numpy()
        return np.array([xywhr[idx][0], xywhr[idx][1]], dtype=np.float32)

    xyxy = detections.xyxy.cpu().numpy()
    x1, y1, x2, y2 = xyxy[idx]
    return np.array([(x1 + x2) / 2, (y1 + y2) / 2], dtype=np.float32)


def detection_polygon(detections, idx):
    if hasattr(detections, "xyxyxyxy") and detections.xyxyxyxy is not None:
        return detections.xyxyxyxy[idx].cpu().numpy().astype(np.float32)

    xyxy = detections.xyxy.cpu().numpy()
    x1, y1, x2, y2 = xyxy[idx]
    return np.array([
        [x1, y1],
        [x2, y1],
        [x2, y2],
        [x1, y2],
    ], dtype=np.float32)


def find_bat_points(frame):
    bat_result = bat_model.predict(
        source=frame,
        conf=0.25,
        imgsz=960,
        verbose=False
    )[0]

    detections = bat_result.obb if bat_result.obb is not None else bat_result.boxes
    bat_points = {}

    if detections is None or len(detections) == 0:
        return bat_points

    for target_name in BAT_TARGET_CLASSES:
        target_ids = [
            class_id for class_id, name in bat_result.names.items()
            if name == target_name
        ]

        if len(target_ids) == 0:
            continue

        target_id = target_ids[0]
        matching_indices = [
            i for i, cls in enumerate(detections.cls)
            if int(cls.item()) == target_id
        ]

        if len(matching_indices) == 0:
            continue

        best_idx = max(
            matching_indices,
            key=lambda i: detections.conf[i].item()
        )

        bat_points[target_name] = {
            "xy": detection_center(detections, best_idx),
            "polygon": detection_polygon(detections, best_idx),
            "conf": float(detections.conf[best_idx].item()),
        }

    return bat_points


def bat_tip_fallback_from_polygon(polygon, elbow_xy):
    distances = np.linalg.norm(polygon - elbow_xy, axis=1)
    furthest_indices = np.argsort(distances)[-2:]
    return np.mean(polygon[furthest_indices], axis=0)


def midpoint(point_a, point_b):
    if point_a is None or point_b is None:
        return None

    return (point_a + point_b) / 2.0


def point_distance(point_a, point_b):
    if point_a is None or point_b is None:
        return None

    return float(np.linalg.norm(point_a - point_b))


def velocity_components(current_xy, previous_xy):
    if current_xy is None or previous_xy is None:
        return None, None, None

    velocity = (current_xy - previous_xy) * fps
    speed = float(np.linalg.norm(velocity))
    return float(velocity[0]), float(velocity[1]), speed


def bat_angle_degrees(polygon):
    if polygon is None:
        return None

    edge_vectors = []
    for idx in range(4):
        edge_vectors.append(polygon[(idx + 1) % 4] - polygon[idx])

    longest_edge = max(edge_vectors, key=lambda edge: np.linalg.norm(edge))
    return float(np.degrees(np.arctan2(longest_edge[1], longest_edge[0])))


def draw_named_point(frame, name, xy, radius=5):
    if xy is None:
        return

    color = POINT_COLORS.get(name, (255, 255, 255))
    x, y = int(xy[0]), int(xy[1])
    cv2.circle(frame, (x, y), radius, color, -1)
    cv2.putText(
        frame,
        name,
        (x + 7, y - 7),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        color,
        1
    )


def robust_threshold(values, upper_percentile, iqr_multiplier):
    values = pd.Series(values).replace([np.inf, -np.inf], np.nan).dropna()

    if len(values) == 0:
        return 0.0

    p_upper = float(values.quantile(upper_percentile))
    median = float(values.median())
    iqr = float(values.quantile(0.75) - values.quantile(0.25))
    return max(p_upper, median + iqr_multiplier * iqr)


def robust_z_nonnegative(series, clip_max=10.0):
    values = pd.to_numeric(series, errors="coerce")
    values = values.replace([np.inf, -np.inf], np.nan)

    median = values.median()
    mad = (values - median).abs().median()

    if pd.isna(median) or pd.isna(mad) or mad < 1e-6:
        return pd.Series(np.zeros(len(values)), index=values.index)

    z = (values - median) / (1.4826 * mad)
    z = z.clip(lower=0.0, upper=clip_max)
    return z.fillna(0.0)


def angle_speed_from_degrees(angle_series, fps):
    angles = pd.to_numeric(angle_series, errors="coerce")
    angles = angles.interpolate(limit=5, limit_direction="both")

    if angles.isna().all():
        return pd.Series(np.zeros(len(angles)), index=angles.index)

    angles = angles.ffill().bfill()
    radians = np.deg2rad(angles.to_numpy(dtype=float))
    unwrapped = np.unwrap(radians)
    omega = np.abs(np.diff(unwrapped, prepend=unwrapped[0])) * fps
    return pd.Series(omega, index=angles.index)


def zero_series(df):
    return pd.Series(np.zeros(len(df)), index=df.index)


def numeric_series(df, column):
    if column not in df.columns:
        return zero_series(df)

    return pd.to_numeric(df[column], errors="coerce")


def filled_xy(df, x_col, y_col):
    x = numeric_series(df, x_col)
    y = numeric_series(df, y_col)

    x = x.interpolate(limit=5, limit_direction="both")
    y = y.interpolate(limit=5, limit_direction="both")

    return x.ffill().bfill(), y.ffill().bfill()


def xy_speed(df, x_col, y_col, fps):
    if x_col not in df.columns or y_col not in df.columns:
        return zero_series(df)

    x, y = filled_xy(df, x_col, y_col)
    dx = x.diff().fillna(0.0)
    dy = y.diff().fillna(0.0)
    return pd.Series(np.sqrt(dx * dx + dy * dy) * fps, index=df.index)


def body_scale_series(df):
    if "body_scale" in df.columns:
        scale = numeric_series(df, "body_scale")
    else:
        shoulder_x = numeric_series(df, "shoulder_midpoint_x")
        shoulder_y = numeric_series(df, "shoulder_midpoint_y")
        hip_x = numeric_series(df, "hip_midpoint_x")
        hip_y = numeric_series(df, "hip_midpoint_y")
        scale = np.sqrt((shoulder_x - hip_x) ** 2 + (shoulder_y - hip_y) ** 2)

    scale = pd.Series(scale, index=df.index).replace([np.inf, -np.inf], np.nan)
    scale = scale.interpolate(limit=10, limit_direction="both")

    fallback = scale.median()
    if pd.isna(fallback) or fallback < 20:
        fallback = max(50.0, 0.15 * max(w, h))

    return scale.fillna(fallback).clip(lower=20.0)


def add_motion_features(df, fps):
    df = df.copy()

    bat_tip_speed_smooth = smooth_signal(numeric_series(df, "bat_tip_speed"), window=7)
    hand_speed_smooth = smooth_signal(numeric_series(df, "hand_speed"), window=7)
    body_scale = body_scale_series(df)

    bat_tip_speed_norm = bat_tip_speed_smooth / body_scale
    hand_speed_norm = hand_speed_smooth / body_scale

    bat_angular_speed = angle_speed_from_degrees(df["bat_angle_deg"], fps)
    bat_angular_speed_smooth = smooth_signal(bat_angular_speed, window=7)

    source = df["bat_tip_source"].fillna("").astype(str)
    conf = pd.to_numeric(df["bat_tip_conf"], errors="coerce").fillna(0.0)
    quality = pd.Series(
        np.where(
            source.eq("detected"),
            conf.clip(0.0, 1.0),
            np.where(source.eq("fallback_from_bat_polygon"), 0.35, 0.10)
        ),
        index=df.index
    )

    z_tip = robust_z_nonnegative(bat_tip_speed_norm)
    z_hand = robust_z_nonnegative(hand_speed_norm)
    z_angle = robust_z_nonnegative(bat_angular_speed_smooth)

    df["movement_energy"] = (
        1.00 * z_tip * quality.clip(lower=0.20)
        + 0.50 * z_hand
        + 0.50 * z_angle
    )
    df["movement_energy"] = smooth_signal(df["movement_energy"], window=7)

    return df


def add_trigger_features(df, fps):
    df = df.copy()

    scale = body_scale_series(df)
    df["body_scale_filled"] = scale

    front_foot_speed = smooth_signal(numeric_series(df, "front_foot_speed"), window=7)
    back_foot_speed = smooth_signal(numeric_series(df, "back_foot_speed"), window=7)
    front_knee_speed = smooth_signal(xy_speed(df, "front_knee_x", "front_knee_y", fps), window=7)
    left_knee_speed = smooth_signal(xy_speed(df, "left_knee_x", "left_knee_y", fps), window=7)
    right_knee_speed = smooth_signal(xy_speed(df, "right_knee_x", "right_knee_y", fps), window=7)
    hip_speed = smooth_signal(xy_speed(df, "hip_midpoint_x", "hip_midpoint_y", fps), window=7)
    hand_speed = smooth_signal(numeric_series(df, "hand_speed"), window=7)
    bat_tip_speed = smooth_signal(numeric_series(df, "bat_tip_speed"), window=7)

    if all(col in df.columns for col in (
        "tracked_head_x",
        "tracked_head_y",
        "hip_midpoint_x",
        "hip_midpoint_y",
    )):
        head_x, head_y = filled_xy(df, "tracked_head_x", "tracked_head_y")
        hip_x, hip_y = filled_xy(df, "hip_midpoint_x", "hip_midpoint_y")
        df["_head_rel_hip_x"] = head_x - hip_x
        df["_head_rel_hip_y"] = head_y - hip_y
        head_rel_speed = smooth_signal(xy_speed(df, "_head_rel_hip_x", "_head_rel_hip_y", fps), window=7)
    else:
        head_rel_speed = zero_series(df)

    if "stance_width" in df.columns:
        stance_width = numeric_series(df, "stance_width").interpolate(limit=5, limit_direction="both")
        stance_change_speed = smooth_signal(stance_width.diff().abs().fillna(0.0) * fps, window=7)
    else:
        stance_change_speed = zero_series(df)

    df["trigger_front_foot_norm"] = front_foot_speed / scale
    df["trigger_back_foot_norm"] = back_foot_speed / scale
    df["trigger_foot_norm"] = pd.concat([
        df["trigger_front_foot_norm"],
        df["trigger_back_foot_norm"],
    ], axis=1).max(axis=1)
    df["trigger_knee_norm"] = pd.concat([
        front_knee_speed / scale,
        left_knee_speed / scale,
        right_knee_speed / scale,
    ], axis=1).max(axis=1)
    df["trigger_hip_norm"] = hip_speed / scale
    df["trigger_head_rel_norm"] = head_rel_speed / scale
    df["trigger_stance_change_norm"] = stance_change_speed / scale
    df["trigger_hand_norm"] = hand_speed / scale
    df["trigger_bat_tip_norm"] = bat_tip_speed / scale

    df["trigger_energy"] = (
        1.00 * robust_z_nonnegative(df["trigger_foot_norm"])
        + 0.80 * robust_z_nonnegative(df["trigger_knee_norm"])
        + 0.60 * robust_z_nonnegative(df["trigger_stance_change_norm"])
        + 0.50 * robust_z_nonnegative(df["trigger_hip_norm"])
        + 0.40 * robust_z_nonnegative(df["trigger_head_rel_norm"])
        + 0.35 * robust_z_nonnegative(df["trigger_hand_norm"])
        + 0.20 * robust_z_nonnegative(df["trigger_bat_tip_norm"])
    )
    df["trigger_energy"] = smooth_signal(df["trigger_energy"], window=7)

    return df


def find_swing_peaks(df, fps):
    if len(df) < 3 or "movement_energy" not in df:
        return []

    energy = pd.to_numeric(df["movement_energy"], errors="coerce").fillna(0.0)
    energy = smooth_signal(energy, window=7)
    df["movement_energy"] = energy

    threshold = robust_threshold(energy, 0.85, 2.0)
    values = energy.to_numpy(dtype=float)
    max_value = float(np.nanmax(values))

    if threshold >= max_value:
        threshold = float(energy.quantile(0.95))

    candidate_peaks = []

    for idx in range(1, len(values) - 1):
        if (
            values[idx] > threshold
            and values[idx] >= values[idx - 1]
            and values[idx] >= values[idx + 1]
        ):
            candidate_peaks.append(idx)

    if len(candidate_peaks) == 0:
        return []

    min_spacing = max(1, int(round(fps * 0.60)))
    merged_peaks = []

    for peak_idx in candidate_peaks:
        if len(merged_peaks) == 0:
            merged_peaks.append(peak_idx)
            continue

        previous_peak_idx = merged_peaks[-1]
        if peak_idx - previous_peak_idx < min_spacing:
            if values[peak_idx] > values[previous_peak_idx]:
                merged_peaks[-1] = peak_idx
        else:
            merged_peaks.append(peak_idx)

    return merged_peaks


def find_swing_bounds(energy, peak_idx, low_threshold, fps):
    values = np.asarray(energy, dtype=float)
    start_quiet_frames = max(3, int(round(0.15 * fps)))
    end_quiet_frames = max(4, int(round(0.25 * fps)))
    search_radius = max(int(round(fps * 1.75)), end_quiet_frames)
    start_limit = max(0, peak_idx - search_radius)
    end_limit = min(len(values) - 1, peak_idx + search_radius)

    swing_start = start_limit
    quiet_count = 0

    for idx in range(peak_idx, start_limit - 1, -1):
        if values[idx] < low_threshold:
            quiet_count += 1
            if quiet_count >= start_quiet_frames:
                swing_start = idx + quiet_count
                break
        else:
            quiet_count = 0

    swing_end = end_limit
    quiet_count = 0

    for idx in range(peak_idx, end_limit + 1):
        if values[idx] < low_threshold:
            quiet_count += 1
            if quiet_count >= end_quiet_frames:
                swing_end = idx - quiet_count + 1
                break
        else:
            quiet_count = 0

    swing_start = max(0, swing_start - int(round(0.10 * fps)))
    swing_end = min(len(values) - 1, swing_end + int(round(0.20 * fps)))

    return swing_start, swing_end


def find_activity_components(active_mask, start_idx):
    components = []
    in_component = False
    comp_start = None

    for offset, active in enumerate(active_mask):
        idx = start_idx + offset

        if active and not in_component:
            in_component = True
            comp_start = idx

        if not active and in_component:
            components.append((comp_start, idx - 1))
            in_component = False
            comp_start = None

    if in_component:
        components.append((comp_start, start_idx + len(active_mask) - 1))

    return components


def close_small_gaps(active_mask, max_gap_frames):
    active_mask = np.asarray(active_mask, dtype=bool).copy()
    i = 0
    n = len(active_mask)

    while i < n:
        if active_mask[i]:
            i += 1
            continue

        gap_start = i
        while i < n and not active_mask[i]:
            i += 1
        gap_end = i - 1

        left_active = gap_start > 0 and active_mask[gap_start - 1]
        right_active = gap_end < n - 1 and active_mask[gap_end + 1]
        if left_active and right_active and gap_end - gap_start + 1 <= max_gap_frames:
            active_mask[gap_start:gap_end + 1] = True

    return active_mask


def find_trigger_bounds(df, swing_start_idx, fps):
    if swing_start_idx <= 0:
        return None, None

    pre_window_frames = int(round(2.0 * fps))
    guard_frames = max(1, int(round(0.05 * fps)))
    search_start = max(0, swing_start_idx - pre_window_frames)
    search_end = max(search_start, swing_start_idx - guard_frames)

    if search_end <= search_start + int(0.25 * fps):
        return None, None

    energy = numeric_series(df, "trigger_energy").fillna(0.0)
    window = energy.iloc[search_start:search_end + 1]
    if len(window) < int(0.25 * fps):
        return None, None

    baseline_len = max(5, int(round(0.50 * len(window))))
    baseline = window.iloc[:baseline_len]

    med = float(baseline.median())
    mad = float((baseline - med).abs().median())

    if mad < 1e-6:
        low_threshold = float(window.quantile(0.55))
        high_threshold = float(window.quantile(0.75))
    else:
        low_threshold = med + 0.75 * mad
        high_threshold = med + 2.00 * mad

    low_threshold = max(low_threshold, float(window.quantile(0.45)))
    high_threshold = max(high_threshold, float(window.quantile(0.65)))

    active = window.to_numpy(dtype=float) > high_threshold
    active = close_small_gaps(active, max_gap_frames=max(1, int(round(0.10 * fps))))
    components = find_activity_components(active, search_start)

    min_duration_frames = max(3, int(round(0.12 * fps)))
    max_gap_to_swing = int(round(0.60 * fps))
    valid_components = []

    for comp_start, comp_end in components:
        duration = comp_end - comp_start + 1
        gap_to_swing = swing_start_idx - comp_end
        if duration < min_duration_frames or gap_to_swing > max_gap_to_swing:
            continue

        local_energy = energy.iloc[comp_start:comp_end + 1]
        score = float(local_energy.sum()) + 2.0 * float(local_energy.max()) - 0.03 * gap_to_swing
        valid_components.append((score, comp_start, comp_end))

    if len(valid_components) == 0:
        for comp_start, comp_end in components:
            duration = comp_end - comp_start + 1
            if duration < min_duration_frames:
                continue

            local_energy = energy.iloc[comp_start:comp_end + 1]
            score = float(local_energy.sum()) + 2.0 * float(local_energy.max())
            valid_components.append((score, comp_start, comp_end))

    if len(valid_components) == 0:
        low_active = window.to_numpy(dtype=float) > low_threshold
        low_active = close_small_gaps(low_active, max_gap_frames=max(1, int(round(0.15 * fps))))
        for comp_start, comp_end in find_activity_components(low_active, search_start):
            duration = comp_end - comp_start + 1
            if duration < min_duration_frames:
                continue

            local_energy = energy.iloc[comp_start:comp_end + 1]
            score = float(local_energy.sum()) + 2.0 * float(local_energy.max())
            valid_components.append((score, comp_start, comp_end))

    if len(valid_components) == 0:
        return None, None

    valid_components.sort(reverse=True)
    _, trigger_start, trigger_end = valid_components[0]

    values = energy.to_numpy(dtype=float)
    quiet_frames = max(3, int(round(0.12 * fps)))

    idx = trigger_start
    quiet_count = 0
    while idx > search_start:
        if values[idx] < low_threshold:
            quiet_count += 1
            if quiet_count >= quiet_frames:
                trigger_start = idx + quiet_count
                break
        else:
            quiet_count = 0
        idx -= 1

    idx = trigger_end
    quiet_count = 0
    while idx < swing_start_idx - 1:
        if values[idx] < low_threshold:
            quiet_count += 1
            if quiet_count >= quiet_frames:
                trigger_end = idx - quiet_count + 1
                break
        else:
            quiet_count = 0
        idx += 1

    trigger_end = min(trigger_end, swing_start_idx - 1)
    duration = trigger_end - trigger_start + 1

    if duration < min_duration_frames or duration > int(round(1.5 * fps)):
        return None, None

    return trigger_start, trigger_end


def frame_time_label(df, idx):
    frame_num = int(df.iloc[idx]["frame"])
    time_sec = float(df.iloc[idx]["time_sec"])
    return f"{frame_num} ({time_sec:.2f}s)"


def print_shot_events(events, df):
    for shot_idx, event in enumerate(events, start=1):
        head_metrics = head_metrics_for_event(df, event, fps)
        if event["trigger_start"] is None:
            trigger_start = "None"
        else:
            trigger_start = frame_time_label(df, event["trigger_start"])

        if event["trigger_end"] is None:
            trigger_end = "None"
        else:
            trigger_end = frame_time_label(df, event["trigger_end"])

        print(
            f"Shot {shot_idx}: "
            f"trigger_start={trigger_start}, "
            f"trigger_end={trigger_end}, "
            f"swing_start={frame_time_label(df, event['swing_start'])}, "
            f"swing_peak={frame_time_label(df, event['swing_peak'])}, "
            f"swing_end={frame_time_label(df, event['swing_end'])}, "
            f"setup_head=({format_metric(head_metrics['setup_head_x'])}, "
            f"{format_metric(head_metrics['setup_head_y'])}), "
            f"setup_stance_width={format_metric(head_metrics['setup_stance_width'])}, "
            f"max_head_movement={format_metric(head_metrics['max_head_movement'])}, "
            f"head_stability={format_metric(head_metrics['head_stability'])}, "
            f"head_front_knee_dx={format_metric(head_metrics['head_front_knee_dx'])}, "
            f"head_over_knee_score={format_metric(head_metrics['head_over_knee_score'])}, "
            f"head_vs_hip_lead_setup={format_metric(head_metrics['head_vs_hip_lead_setup'])}, "
            f"head_vs_hip_lead_contact={format_metric(head_metrics['head_vs_hip_lead_contact'])}, "
            f"head_vs_hip_lead_change={format_metric(head_metrics['head_vs_hip_lead_change'])}"
        )


def print_batting_report(events, df, fps):
    print_shot_events(events, df)

    print()
    print("Batting report")
    if len(events) == 0:
        print("No shots detected.")
        return

    metrics_by_shot = [
        batting_metrics_for_event(df, event, fps)
        for event in events
    ]

    for shot_idx, metrics in enumerate(metrics_by_shot, start=1):
        head_movement_label = score_label(metrics["max_head_movement"], 0.15, 0.30)
        head_knee_label = score_label(metrics["head_over_knee_score"], 0.25, 0.50)
        stance_ratio = metrics["stance_to_shoulder_ratio"]
        stance_label = "unknown"
        if stance_ratio is not None:
            stance_label = "normal" if 1.0 <= stance_ratio <= 1.5 else "check"

        print(f"Shot {shot_idx}")
        print(
            f"  Head: movement={format_metric(metrics['max_head_movement'])} "
            f"({head_movement_label}), over_knee={format_metric(metrics['head_over_knee_score'])} "
            f"({head_knee_label})"
        )
        print(
            f"  Trigger: duration={format_metric(metrics['trigger_duration_sec'])}s, "
            f"gap={format_metric(metrics['trigger_to_swing_gap_sec'])}s, "
            f"area={format_metric(metrics['trigger_energy_area'])}, "
            f"peak={format_metric(metrics['trigger_energy_peak'])}"
        )
        print(
            f"  Stride: length={format_metric(metrics['stride_length_norm'])}x stance, "
            f"dx={format_metric(metrics['stride_dx_norm'])}, "
            f"dy={format_metric(metrics['stride_dy_norm'])}, "
            f"angle={format_metric(metrics['stride_angle_deg'])}deg"
        )
        print(
            f"  Balance: head_inside_base={format_bool(metrics['head_inside_base'])}, "
            f"hip_inside_base={format_bool(metrics['hip_inside_base'])}, "
            f"head_base_offset={format_metric(metrics['head_base_offset_norm'])}, "
            f"hip_base_offset={format_metric(metrics['hip_base_offset_norm'])} "
            f"({metrics['balance_label']})"
        )
        print(
            f"  Swing: backlift_height={format_metric(metrics['backlift_height_norm'])}, "
            f"straightness_mean={format_metric(metrics['swing_straightness_mean'])}, "
            f"straightness_max={format_metric(metrics['swing_straightness_max'])} "
            f"({metrics['swing_label']})"
        )
        print(
            f"  Stance: width={format_metric(metrics['setup_stance_width'])}, "
            f"shoulders={format_metric(metrics['setup_shoulder_width'])}, "
            f"stance/shoulders={format_metric(stance_ratio)} ({stance_label})"
        )

    consistency = batting_consistency_report(metrics_by_shot)
    print("Consistency")
    for key, value in consistency.items():
        print(f"  {key}={format_metric(value)} ({score_label(value, 0.15, 0.30)})")


def print_trigger_debug(df, event, fps):
    swing_start = event["swing_start"]
    search_start = max(0, swing_start - int(round(2.0 * fps)))
    window = df.iloc[search_start:swing_start + 1]

    print("Trigger debug:")
    print(f"  swing_start={frame_time_label(df, swing_start)}")
    print(f"  trigger_start={event['trigger_start']}")
    print(f"  trigger_end={event['trigger_end']}")
    print(f"  max_trigger_energy={window['trigger_energy'].max():.3f}")
    print(f"  median_trigger_energy={window['trigger_energy'].median():.3f}")
    print(f"  max_foot={window['trigger_foot_norm'].max():.3f}")
    print(f"  max_knee={window['trigger_knee_norm'].max():.3f}")
    print(f"  max_hip={window['trigger_hip_norm'].max():.3f}")
    print(f"  max_head_rel={window['trigger_head_rel_norm'].max():.3f}")
    print(f"  max_stance_change={window['trigger_stance_change_norm'].max():.3f}")
    print()


def append_non_overlapping_event(events, event, energy):
    if len(events) == 0 or event["swing_start"] > events[-1]["swing_end"]:
        events.append(event)
        return

    previous_event = events[-1]
    if energy[event["swing_peak"]] > energy[previous_event["swing_peak"]]:
        events[-1] = event


def segment_shots(df, fps):
    if len(df) == 0:
        return [], df

    df = add_motion_features(df, fps)
    df = add_trigger_features(df, fps)
    peaks = find_swing_peaks(df, fps)
    energy_series = pd.Series(df["movement_energy"].to_numpy(dtype=float))
    med = float(energy_series.median())
    mad = float((energy_series - med).abs().median())
    low_threshold = float(energy_series.quantile(0.60))
    high_threshold = float(energy_series.quantile(0.85))

    if mad >= 1e-6:
        low_threshold = med + 0.75 * mad
        high_threshold = med + 2.0 * mad

    energy = energy_series.to_numpy(dtype=float)
    events = []

    for peak_idx in peaks:
        if energy[peak_idx] < high_threshold:
            continue

        swing_start, swing_end = find_swing_bounds(
            energy,
            peak_idx,
            low_threshold,
            fps
        )

        duration = swing_end - swing_start
        if duration < int(round(0.25 * fps)):
            continue

        if duration > int(round(2.5 * fps)):
            continue

        trigger_start, trigger_end = find_trigger_bounds(df, swing_start, fps)
        append_non_overlapping_event(events, {
            "trigger_start": trigger_start,
            "trigger_end": trigger_end,
            "swing_start": swing_start,
            "swing_peak": peak_idx,
            "swing_end": swing_end,
        }, energy)

    return events, df


head_tracker = PointKalmanTracker(
    fps=fps,

    # Tune these two numbers first.
    # Higher process_noise = follows quick head movement more aggressively.
    # Higher measurement_noise = smoother but more lag.
    process_noise=45.0,
    measurement_noise=90.0,
    frame_size=(w, h),
)

bat_tip_tracker = PointKalmanTracker(
    fps=fps,
    process_noise=140.0,
    measurement_noise=70.0,
    frame_size=(w, h),
)

body_trackers = {
    key: PointKalmanTracker(
        fps=fps,
        process_noise=80.0,
        measurement_noise=90.0,
        frame_size=(w, h),
    )
    for key in BODY_KPTS
}

frame_idx = 0
previous_bat_tip_xy = None
previous_front_foot_xy = None
previous_back_foot_xy = None
previous_hand_mid_xy = None

for result in pose_model.predict(
    source=VIDEO_IN,
    stream=True,
    verbose=False
):
    frame = result.orig_img.copy()
    bat_points = find_bat_points(frame)

    measurement_xy = None
    measurement_conf = 0.0
    detection_method = "none"
    body_points = {
        key: {"xy": None, "conf": 0.0}
        for key in BODY_KPTS
    }

    # get the xy point of the head from the current frame
    if result.keypoints is not None and result.boxes is not None:
        boxes = result.boxes.xyxy.cpu().numpy()
        keypoints = result.keypoints.data.cpu().numpy()

        if len(boxes) > 0:
            # Assume the batter is the largest detected person.
            areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
            person_idx = int(np.argmax(areas))

            kpts = keypoints[person_idx]
            box = boxes[person_idx]

            for key, kpt_idx in BODY_KPTS.items():
                xy, conf = get_visible_keypoint(kpts, kpt_idx, KPT_CONF_THRESHOLD)
                body_points[key] = {
                    "xy": xy,
                    "conf": conf,
                }

            visible_head_points = []
            visible_head_confs = []

            for idx in HEAD_KPTS:
                x, y, conf = kpts[idx]

                if conf > KPT_CONF_THRESHOLD:
                    visible_head_points.append([x, y])
                    visible_head_confs.append(conf)

            if len(visible_head_points) > 0:
                measurement_xy = np.mean(visible_head_points, axis=0)
                measurement_conf = float(np.mean(visible_head_confs))
                detection_method = "head_keypoints"
            else:
                # Helmet/head keypoints can vanish from side view.
                # Fallback: approximate head as top-center of person box.
                x1, y1, x2, y2 = box
                measurement_xy = np.array([
                    (x1 + x2) / 2,
                    y1 + 0.08 * (y2 - y1)
                ], dtype=np.float32)

                # Lower confidence because this is only an approximation.
                measurement_conf = 0.20
                detection_method = "bbox_top"

    tracked_xy, kalman_method = head_tracker.update(
        measurement_xy=measurement_xy,
        measurement_conf=measurement_conf
    )

    raw_cricket_bat = bat_points.get("cricket-bat")
    raw_bat_tip = bat_points.get("bat-tip")

    bat_polygon = None
    cricket_bat_conf = 0.0

    if raw_cricket_bat is not None:
        cricket_bat_conf = float(raw_cricket_bat["conf"])
        bat_polygon = raw_cricket_bat["polygon"]

    bat_tip_measurement = None
    bat_tip_measurement_conf = 0.0
    bat_tip_source = "none"
    right_elbow_xy = body_points["right_elbow"]["xy"]

    if raw_bat_tip is not None:
        bat_tip_measurement = raw_bat_tip["xy"]
        bat_tip_measurement_conf = float(raw_bat_tip["conf"])
        bat_tip_source = "detected"
    elif raw_cricket_bat is not None and right_elbow_xy is not None:
        bat_tip_measurement = bat_tip_fallback_from_polygon(
            raw_cricket_bat["polygon"],
            right_elbow_xy
        )
        bat_tip_measurement_conf = 0.20
        bat_tip_source = "fallback_from_bat_polygon"

    tracked_bat_tip, bat_tip_kalman_method = bat_tip_tracker.update(
        measurement_xy=bat_tip_measurement,
        measurement_conf=bat_tip_measurement_conf
    )

    if bat_tip_measurement is None:
        bat_tip_source = bat_tip_kalman_method

    tracked_body_points = {}
    for key, point_data in body_points.items():
        tracked_body_xy, body_kalman_method = body_trackers[key].update(
            measurement_xy=point_data["xy"],
            measurement_conf=point_data["conf"]
        )
        tracked_body_points[key] = {
            "xy": tracked_body_xy,
            "raw_xy": point_data["xy"],
            "conf": point_data["conf"],
            "kalman_method": body_kalman_method,
        }

    if tracked_xy is not None:
        x, y = int(tracked_xy[0]), int(tracked_xy[1])

        # Draw Kalman-smoothed head point.
        cv2.circle(frame, (x, y), 8, (0, 255, 0), -1)

        # Draw raw measurement too, smaller and blue, so you can compare jitter.
        if measurement_xy is not None:
            mx, my = int(measurement_xy[0]), int(measurement_xy[1])
            cv2.circle(frame, (mx, my), 4, (255, 0, 0), -1)

        label = f"{detection_method} | {kalman_method}"
        cv2.putText(
            frame,
            label,
            (x + 10, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 0),
            2
        )

    if bat_polygon is not None:
        bat_center = np.mean(bat_polygon, axis=0)
        bx, by = int(bat_center[0]), int(bat_center[1])
        color = BAT_COLORS["cricket-bat"]
        polygon = bat_polygon.astype(np.int32).reshape((-1, 1, 2))
        cv2.polylines(frame, [polygon], isClosed=True, color=color, thickness=3)

        cv2.putText(
            frame,
            f"cricket-bat {cricket_bat_conf:.2f}",
            (bx + 10, by - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2
        )

    if tracked_bat_tip is not None:
        tx, ty = int(tracked_bat_tip[0]), int(tracked_bat_tip[1])
        color = BAT_COLORS["bat-tip"]
        cv2.circle(frame, (tx, ty), 7, color, -1)
        cv2.putText(
            frame,
            f"bat-tip {bat_tip_source}",
            (tx + 10, ty - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2
        )

    left_shoulder_xy = tracked_body_points["left_shoulder"]["xy"]
    right_shoulder_xy = tracked_body_points["right_shoulder"]["xy"]
    left_hip_xy = tracked_body_points["left_hip"]["xy"]
    right_hip_xy = tracked_body_points["right_hip"]["xy"]
    left_wrist_xy = tracked_body_points["left_wrist"]["xy"]
    right_wrist_xy = tracked_body_points["right_wrist"]["xy"]
    front_knee_xy = tracked_body_points[FRONT_KNEE_KEY]["xy"]
    front_foot_xy = tracked_body_points[FRONT_FOOT_KEY]["xy"]
    back_foot_xy = tracked_body_points[BACK_FOOT_KEY]["xy"]

    shoulder_midpoint_xy = midpoint(left_shoulder_xy, right_shoulder_xy)
    hip_midpoint_xy = midpoint(left_hip_xy, right_hip_xy)
    hand_midpoint_xy = midpoint(left_wrist_xy, right_wrist_xy)
    stance_width = point_distance(front_foot_xy, back_foot_xy)
    body_scale = point_distance(shoulder_midpoint_xy, hip_midpoint_xy)

    if body_scale is None or body_scale < 20:
        body_scale = stance_width

    bat_angle_deg = bat_angle_degrees(bat_polygon)

    for key, point_data in tracked_body_points.items():
        draw_named_point(frame, key, point_data["xy"])

    draw_named_point(frame, "shoulder_midpoint", shoulder_midpoint_xy, radius=6)
    draw_named_point(frame, "hip_midpoint", hip_midpoint_xy, radius=6)
    draw_named_point(frame, "hand_midpoint", hand_midpoint_xy, radius=6)

    cricket_bat_center = None
    if bat_polygon is not None:
        cricket_bat_center = np.mean(bat_polygon, axis=0)

    bat_tip_vx, bat_tip_vy, bat_tip_speed = velocity_components(
        tracked_bat_tip,
        previous_bat_tip_xy
    )
    front_foot_vx, front_foot_vy, front_foot_speed = velocity_components(
        front_foot_xy,
        previous_front_foot_xy
    )
    back_foot_vx, back_foot_vy, back_foot_speed = velocity_components(
        back_foot_xy,
        previous_back_foot_xy
    )
    hand_vx, hand_vy, hand_speed = velocity_components(
        hand_midpoint_xy,
        previous_hand_mid_xy
    )

    row = {
        "frame": frame_idx,
        "time_sec": frame_idx / fps,
        "raw_head_x": None if measurement_xy is None else float(measurement_xy[0]),
        "raw_head_y": None if measurement_xy is None else float(measurement_xy[1]),
        "tracked_head_x": None if tracked_xy is None else float(tracked_xy[0]),
        "tracked_head_y": None if tracked_xy is None else float(tracked_xy[1]),
        "measurement_conf": float(measurement_conf),
        "detection_method": detection_method,
        "kalman_method": kalman_method,
        "bat_tip_x": None if tracked_bat_tip is None else float(tracked_bat_tip[0]),
        "bat_tip_y": None if tracked_bat_tip is None else float(tracked_bat_tip[1]),
        "bat_tip_conf": float(bat_tip_measurement_conf) if bat_tip_measurement is not None else 0.0,
        "bat_tip_source": bat_tip_source,
        "bat_tip_kalman_method": bat_tip_kalman_method,
        "cricket_bat_x": None if cricket_bat_center is None else float(cricket_bat_center[0]),
        "cricket_bat_y": None if cricket_bat_center is None else float(cricket_bat_center[1]),
        "cricket_bat_conf": float(cricket_bat_conf),
        "front_knee_x": None if front_knee_xy is None else float(front_knee_xy[0]),
        "front_knee_y": None if front_knee_xy is None else float(front_knee_xy[1]),
        "front_knee_conf": float(tracked_body_points[FRONT_KNEE_KEY]["conf"]),
        "front_foot_x": None if front_foot_xy is None else float(front_foot_xy[0]),
        "front_foot_y": None if front_foot_xy is None else float(front_foot_xy[1]),
        "front_foot_conf": float(tracked_body_points[FRONT_FOOT_KEY]["conf"]),
        "back_foot_x": None if back_foot_xy is None else float(back_foot_xy[0]),
        "back_foot_y": None if back_foot_xy is None else float(back_foot_xy[1]),
        "back_foot_conf": float(tracked_body_points[BACK_FOOT_KEY]["conf"]),
        "stance_width": stance_width,
        "shoulder_midpoint_x": None if shoulder_midpoint_xy is None else float(shoulder_midpoint_xy[0]),
        "shoulder_midpoint_y": None if shoulder_midpoint_xy is None else float(shoulder_midpoint_xy[1]),
        "hip_midpoint_x": None if hip_midpoint_xy is None else float(hip_midpoint_xy[0]),
        "hip_midpoint_y": None if hip_midpoint_xy is None else float(hip_midpoint_xy[1]),
        "hand_midpoint_x": None if hand_midpoint_xy is None else float(hand_midpoint_xy[0]),
        "hand_midpoint_y": None if hand_midpoint_xy is None else float(hand_midpoint_xy[1]),
        "body_scale": body_scale,
        "bat_angle_deg": bat_angle_deg,
        "bat_tip_vx": bat_tip_vx,
        "bat_tip_vy": bat_tip_vy,
        "bat_tip_speed": bat_tip_speed,
        "front_foot_vx": front_foot_vx,
        "front_foot_vy": front_foot_vy,
        "front_foot_speed": front_foot_speed,
        "back_foot_vx": back_foot_vx,
        "back_foot_vy": back_foot_vy,
        "back_foot_speed": back_foot_speed,
        "hand_vx": hand_vx,
        "hand_vy": hand_vy,
        "hand_speed": hand_speed,
    }

    for key, point_data in tracked_body_points.items():
        xy = point_data["xy"]
        row[f"{key}_x"] = None if xy is None else float(xy[0])
        row[f"{key}_y"] = None if xy is None else float(xy[1])
        row[f"{key}_conf"] = float(point_data["conf"])
        row[f"{key}_kalman_method"] = point_data["kalman_method"]

    for corner_idx in range(4):
        corner = None if bat_polygon is None else bat_polygon[corner_idx]
        point_num = corner_idx + 1
        row[f"cricket_bat_p{point_num}_x"] = None if corner is None else float(corner[0])
        row[f"cricket_bat_p{point_num}_y"] = None if corner is None else float(corner[1])

    rows.append(row)

    previous_bat_tip_xy = None if tracked_bat_tip is None else np.array(tracked_bat_tip, dtype=np.float32)
    previous_front_foot_xy = None if front_foot_xy is None else np.array(front_foot_xy, dtype=np.float32)
    previous_back_foot_xy = None if back_foot_xy is None else np.array(back_foot_xy, dtype=np.float32)
    previous_hand_mid_xy = None if hand_midpoint_xy is None else np.array(hand_midpoint_xy, dtype=np.float32)

    writer.write(frame)
    frame_idx += 1

writer.release()

frame_df = pd.DataFrame(rows)
shot_events, frame_df = segment_shots(frame_df.copy(), fps)
frame_df.to_csv(CSV_OUT, index=False)

swing_ranges = [(event["swing_start"], event["swing_end"]) for event in shot_events]
if swing_ranges:
    cap = cv2.VideoCapture(VIDEO_OUT)
    temp_out = VIDEO_OUT + ".tmp.mp4"
    overlay_writer = cv2.VideoWriter(temp_out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    overlay_frame_idx = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        if any(start <= overlay_frame_idx <= end for start, end in swing_ranges):
            cv2.putText(frame, "swing", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)

        overlay_writer.write(frame)
        overlay_frame_idx += 1

    cap.release()
    overlay_writer.release()
    os.replace(temp_out, VIDEO_OUT)

print(f"Saved video: {VIDEO_OUT}")
print(f"Saved CSV: {CSV_OUT}")
if DEBUG_TRIGGER:
    for event in shot_events:
        print_trigger_debug(frame_df, event, fps)
print_batting_report(shot_events, frame_df, fps)
