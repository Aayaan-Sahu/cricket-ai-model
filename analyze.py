from ultralytics import YOLO
import cv2
import pandas as pd
import numpy as np

VIDEO_IN = "videos/two-short.mp4"
VIDEO_OUT = "head_and_bat_tracked.mp4"
CSV_OUT = "head_and_bat_positions.csv"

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
# 0 nose, 1 left eye, 2 right eye, 3 left ear, 4 right ear, 8 right elbow
HEAD_KPTS = [0, 1, 2, 3, 4]
RIGHT_ELBOW_KPT = 8
KPT_CONF_THRESHOLD = 0.35
BODY_KPTS = {
    "left_shoulder": 5,
    "right_shoulder": 6,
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
    "left_hip": (128, 255, 0),
    "right_hip": (0, 255, 128),
    "left_knee": (128, 0, 255),
    "right_knee": (0, 128, 255),
    "left_ankle": (255, 255, 0),
    "right_ankle": (255, 0, 255),
    "shoulder_midpoint": (255, 255, 255),
    "hip_midpoint": (180, 180, 180),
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


def get_visible_keypoint(kpts, idx):
    x, y, conf = kpts[idx]

    if conf <= KPT_CONF_THRESHOLD:
        return None, float(conf)

    return np.array([x, y], dtype=np.float32), float(conf)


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


def smooth_signal(series):
    values = pd.to_numeric(series, errors="coerce").fillna(0.0)
    values = values.rolling(window=5, center=True, min_periods=1).median()
    return values.rolling(window=5, center=True, min_periods=1).mean()


def robust_threshold(values, upper_percentile, iqr_multiplier):
    values = pd.Series(values).replace([np.inf, -np.inf], np.nan).dropna()

    if len(values) == 0:
        return 0.0

    p_upper = float(values.quantile(upper_percentile))
    median = float(values.median())
    iqr = float(values.quantile(0.75) - values.quantile(0.25))
    return max(p_upper, median + iqr_multiplier * iqr)


def find_swing_peaks(df, fps):
    if len(df) < 3 or "bat_tip_speed" not in df:
        return []

    smoothed = smooth_signal(df["bat_tip_speed"])
    df["bat_tip_speed_smoothed"] = smoothed

    threshold = robust_threshold(smoothed, 0.90, 3.0)
    candidate_peaks = []
    speed = smoothed.to_numpy(dtype=float)

    for idx in range(1, len(speed) - 1):
        if (
            speed[idx] > threshold
            and speed[idx] >= speed[idx - 1]
            and speed[idx] >= speed[idx + 1]
        ):
            candidate_peaks.append(idx)

    if len(candidate_peaks) == 0:
        return []

    min_spacing = max(1, int(round(fps * 1.0)))
    merged_peaks = []

    for peak_idx in candidate_peaks:
        if len(merged_peaks) == 0:
            merged_peaks.append(peak_idx)
            continue

        previous_peak_idx = merged_peaks[-1]
        if peak_idx - previous_peak_idx < min_spacing:
            if speed[peak_idx] > speed[previous_peak_idx]:
                merged_peaks[-1] = peak_idx
        else:
            merged_peaks.append(peak_idx)

    return merged_peaks


def first_index_at_or_above(values, start_idx, end_idx, threshold):
    for idx in range(start_idx, end_idx + 1):
        if values[idx] >= threshold:
            return idx

    return None


def find_swing_bounds(speed, peak_idx, threshold, fps):
    sustained_frames = 3
    search_radius = max(sustained_frames, int(round(fps * 1.5)))
    start_limit = max(0, peak_idx - search_radius)
    end_limit = min(len(speed) - 1, peak_idx + search_radius)

    swing_start = start_limit
    for idx in range(peak_idx - sustained_frames + 1, start_limit - 1, -1):
        if np.all(speed[idx:idx + sustained_frames] < threshold):
            next_active_idx = first_index_at_or_above(
                speed,
                min(idx + sustained_frames, peak_idx),
                peak_idx,
                threshold
            )
            swing_start = start_limit if next_active_idx is None else next_active_idx
            break

    swing_end = end_limit
    for idx in range(peak_idx, end_limit - sustained_frames + 2):
        if np.all(speed[idx:idx + sustained_frames] < threshold):
            swing_end = idx
            break

    return swing_start, swing_end


def find_trigger_bounds(df, swing_start_idx, fps):
    if swing_start_idx <= 0:
        return None, None

    sustained_frames = 3
    search_radius = max(sustained_frames, int(round(fps * 1.5)))
    start_idx = max(0, swing_start_idx - search_radius)
    end_idx = swing_start_idx - 1

    front_speed = pd.to_numeric(df["front_foot_speed"], errors="coerce").fillna(0.0)
    back_speed = pd.to_numeric(df["back_foot_speed"], errors="coerce").fillna(0.0)
    foot_speed = pd.concat([front_speed, back_speed], axis=1).max(axis=1)
    window = foot_speed.iloc[start_idx:end_idx + 1]

    if len(window) < sustained_frames:
        return None, None

    threshold = robust_threshold(window, 0.70, 1.5)
    window_values = window.to_numpy(dtype=float)

    trigger_start = None
    for offset in range(0, len(window_values) - sustained_frames + 1):
        if np.all(window_values[offset:offset + sustained_frames] > threshold):
            trigger_start = start_idx + offset
            break

    if trigger_start is None:
        return None, None

    active_offsets = np.flatnonzero(window_values > threshold)
    if len(active_offsets) == 0:
        return None, None

    trigger_end = start_idx + int(active_offsets[-1])
    if trigger_end >= swing_start_idx:
        trigger_end = swing_start_idx - 1

    return trigger_start, trigger_end


def frame_time_label(df, idx):
    frame_num = int(df.iloc[idx]["frame"])
    time_sec = float(df.iloc[idx]["time_sec"])
    return f"{frame_num} ({time_sec:.2f}s)"


def print_shot_events(events, df):
    for shot_idx, event in enumerate(events, start=1):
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
            f"swing_end={frame_time_label(df, event['swing_end'])}"
        )


def segment_shots(df, fps):
    if len(df) == 0:
        return []

    peaks = find_swing_peaks(df, fps)
    if len(peaks) == 0:
        return []

    speed = df["bat_tip_speed_smoothed"].to_numpy(dtype=float)
    events = []

    for peak_idx in peaks:
        peak_speed = float(speed[peak_idx])
        swing_threshold = max(float(pd.Series(speed).quantile(0.65)), 0.25 * peak_speed)
        swing_start, swing_end = find_swing_bounds(
            speed,
            peak_idx,
            swing_threshold,
            fps
        )
        trigger_start, trigger_end = find_trigger_bounds(df, swing_start, fps)
        events.append({
            "trigger_start": trigger_start,
            "trigger_end": trigger_end,
            "swing_start": swing_start,
            "swing_peak": peak_idx,
            "swing_end": swing_end,
        })

    return events


class PointKalmanTracker:
    """
    Simple constant-velocity Kalman tracker for a 2D point.

    State:
        [x, y, vx, vy]

    Measurement:
        [x, y]
    """

    def __init__(self, fps, process_noise=35.0, measurement_noise=80.0):
        self.dt = 1.0 / fps
        self.kf = cv2.KalmanFilter(4, 2)

        # State transition matrix.
        # x' = x + vx * dt
        # y' = y + vy * dt
        self.kf.transitionMatrix = np.array([
            [1, 0, self.dt, 0],
            [0, 1, 0, self.dt],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
        ], dtype=np.float32)

        # Measurement matrix: we observe x and y only.
        self.kf.measurementMatrix = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0],
        ], dtype=np.float32)

        # Process noise: higher = allows faster acceleration/change.
        self.kf.processNoiseCov = np.eye(4, dtype=np.float32) * process_noise

        # Measurement noise: higher = trust YOLO measurements less.
        self.base_measurement_noise = measurement_noise
        self.kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * measurement_noise

        # Initial uncertainty.
        self.kf.errorCovPost = np.eye(4, dtype=np.float32) * 500.0

        self.initialized = False
        self.missed_frames = 0

    def initialize(self, x, y):
        self.kf.statePre = np.array([[x], [y], [0], [0]], dtype=np.float32)
        self.kf.statePost = np.array([[x], [y], [0], [0]], dtype=np.float32)
        self.initialized = True
        self.missed_frames = 0

    def update(self, measurement_xy=None, measurement_conf=0.0):
        """
        measurement_xy:
            np.array([x, y]) or None

        measurement_conf:
            0.0 to 1.0. Higher means trust the detection more.
        """

        if not self.initialized:
            if measurement_xy is None:
                return None, "not_initialized"

            self.initialize(float(measurement_xy[0]), float(measurement_xy[1]))
            return measurement_xy.astype(float), "initialized"

        # Always predict first.
        prediction = self.kf.predict()
        pred_xy = np.array([
            float(prediction[0, 0]),
            float(prediction[1, 0])
        ])

        if measurement_xy is None:
            self.missed_frames += 1
            return pred_xy, "kalman_predict_only"

        measurement_xy = np.array(measurement_xy, dtype=np.float32)

        # Reject obvious jumps. This helps when YOLO briefly locks onto
        # another person/object or a bad helmet/head estimate.
        dist = np.linalg.norm(measurement_xy - pred_xy)
        max_reasonable_jump = 0.18 * max(w, h)

        if dist > max_reasonable_jump and self.missed_frames < 8:
            self.missed_frames += 1
            return pred_xy, "kalman_rejected_jump"

        # Adaptive measurement noise:
        # - high-confidence head keypoints: trust measurement more
        # - bbox fallback: trust measurement less
        measurement_conf = float(np.clip(measurement_conf, 0.05, 1.0))
        adaptive_noise = self.base_measurement_noise / measurement_conf
        self.kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * adaptive_noise

        corrected = self.kf.correct(np.array([
            [measurement_xy[0]],
            [measurement_xy[1]]
        ], dtype=np.float32))

        self.missed_frames = 0

        corrected_xy = np.array([
            float(corrected[0, 0]),
            float(corrected[1, 0])
        ])

        return corrected_xy, "kalman_corrected"


head_tracker = PointKalmanTracker(
    fps=fps,

    # Tune these two numbers first.
    # Higher process_noise = follows quick head movement more aggressively.
    # Higher measurement_noise = smoother but more lag.
    process_noise=45.0,
    measurement_noise=90.0
)

bat_tip_tracker = PointKalmanTracker(
    fps=fps,
    process_noise=140.0,
    measurement_noise=70.0
)

body_trackers = {
    key: PointKalmanTracker(
        fps=fps,
        process_noise=80.0,
        measurement_noise=90.0
    )
    for key in BODY_KPTS
}

frame_idx = 0
previous_bat_tip_xy = None
previous_front_foot_xy = None
previous_back_foot_xy = None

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
    right_elbow_xy = None
    right_elbow_conf = 0.0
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

            elbow_x, elbow_y, elbow_conf = kpts[RIGHT_ELBOW_KPT]
            if elbow_conf > KPT_CONF_THRESHOLD:
                right_elbow_xy = np.array([elbow_x, elbow_y], dtype=np.float32)
                right_elbow_conf = float(elbow_conf)

            for key, kpt_idx in BODY_KPTS.items():
                xy, conf = get_visible_keypoint(kpts, kpt_idx)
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
    front_knee_xy = tracked_body_points[FRONT_KNEE_KEY]["xy"]
    front_foot_xy = tracked_body_points[FRONT_FOOT_KEY]["xy"]
    back_foot_xy = tracked_body_points[BACK_FOOT_KEY]["xy"]

    shoulder_midpoint_xy = midpoint(left_shoulder_xy, right_shoulder_xy)
    hip_midpoint_xy = midpoint(left_hip_xy, right_hip_xy)
    stance_width = point_distance(front_foot_xy, back_foot_xy)
    bat_angle_deg = bat_angle_degrees(bat_polygon)

    for key, point_data in tracked_body_points.items():
        draw_named_point(frame, key, point_data["xy"])

    draw_named_point(frame, "shoulder_midpoint", shoulder_midpoint_xy, radius=6)
    draw_named_point(frame, "hip_midpoint", hip_midpoint_xy, radius=6)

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
        "right_elbow_x": None if right_elbow_xy is None else float(right_elbow_xy[0]),
        "right_elbow_y": None if right_elbow_xy is None else float(right_elbow_xy[1]),
        "right_elbow_conf": float(right_elbow_conf),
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

    writer.write(frame)
    frame_idx += 1

writer.release()

frame_df = pd.DataFrame(rows)
shot_events = segment_shots(frame_df.copy(), fps)
frame_df.to_csv(CSV_OUT, index=False)

print(f"Saved video: {VIDEO_OUT}")
print(f"Saved CSV: {CSV_OUT}")
print_shot_events(shot_events, frame_df)
