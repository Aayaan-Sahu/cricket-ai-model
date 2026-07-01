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


def draw_best_ball_box(frame):
    result = ball_model.predict(
        source=frame,
        conf=0.25,
        imgsz=960,
        verbose=False,
    )[0]
    boxes = result.boxes

    if boxes is None or len(boxes) == 0:
        return None, None, None

    best_idx = int(np.argmax(boxes.conf.cpu().numpy()))
    x1, y1, x2, y2 = boxes.xyxy[best_idx].cpu().numpy()
    conf = float(boxes.conf[best_idx].item())
    pt1 = (int(x1), int(y1))
    pt2 = (int(x2), int(y2))

    cv2.rectangle(frame, pt1, pt2, BALL_COLOR, 2)
    cv2.putText(
        frame,
        f"ball {conf:.2f}",
        (pt1[0], max(15, pt1[1] - 7)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        BALL_COLOR,
        1,
    )
    return float((x1 + x2) / 2), float((y1 + y2) / 2), conf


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

    frame_df["right_ankle_speed_smooth"] = smooth_signal(
        frame_df["right_ankle_speed"],
        window=5,
        fill_value=0.0,
    )
    frame_df["left_ankle_speed_smooth"] = smooth_signal(
        frame_df["left_ankle_speed"],
        window=5,
        fill_value=0.0,
    )

    right_start = movement_start(frame_df["right_ankle_speed_smooth"])
    left_start = movement_start(frame_df["left_ankle_speed_smooth"])
    right_landing_idx = first_local_minimum(frame_df["right_ankle_speed_smooth"], right_start)
    left_search_start = max(
        idx for idx in [left_start, right_landing_idx] if idx is not None
    ) if left_start is not None or right_landing_idx is not None else None
    left_landing_idx = first_local_minimum(frame_df["left_ankle_speed_smooth"], left_search_start)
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
    needed = [
        right_landing["right_ankle_x"],
        right_landing["right_ankle_y"],
        left_landing["left_ankle_x"],
        left_landing["left_ankle_y"],
    ]
    if pd.isna(needed).any():
        print("Could not calculate stride: landing ankle positions are missing.")
        return

    right_xy = np.array([right_landing["right_ankle_x"], right_landing["right_ankle_y"]])
    left_xy = np.array([left_landing["left_ankle_x"], left_landing["left_ankle_y"]])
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
        if frame_df["left_knee_angle_deg"].dropna().empty:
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

        landing_angle = frame_df.loc[left_landing_idx, "left_knee_angle_deg"]
        release_angle = frame_df.loc[release_idx, "left_knee_angle_deg"]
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

writer = cv2.VideoWriter(
    VIDEO_OUT,
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (w, h),
)
if not writer.isOpened():
    raise SystemExit(f"Could not open output video: {VIDEO_OUT}")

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
    frame = result.orig_img.copy()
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

    for a_key, b_key in ARM_LINES:
        draw_line(frame, tracked_arms[a_key], tracked_arms[b_key])

    for key, xy in tracked_arms.items():
        draw_point(frame, key, xy)

    for key, xy in tracked_feet.items():
        draw_point(frame, key, xy)

    for key, xy in tracked_lower_body.items():
        draw_point(frame, key, xy)

    draw_point(
        frame,
        "head",
        tracked_head,
        label=f"{head_method} | {kalman_method}",
        radius=8,
    )
    ball_x, ball_y, ball_conf = draw_best_ball_box(frame)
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
        "ball_x": ball_x,
        "ball_y": ball_y,
        "ball_conf": ball_conf,
    }
    for key in ["right_shoulder", "right_elbow", "right_wrist"]:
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
        if wrist is None or ball_x is None
        else float(np.linalg.norm(np.array([ball_x, ball_y]) - np.array(wrist, dtype=float)))
    )
    for key in ["right_ankle", "left_ankle"]:
        xy = tracked_feet[key]
        row[f"{key}_x"] = None if xy is None else float(xy[0])
        row[f"{key}_y"] = None if xy is None else float(xy[1])
        row[f"{key}_conf"] = float(foot_points[key]["conf"])
        row[f"{key}_speed"] = point_speed(xy, previous_feet[key])
        previous_feet[key] = None if xy is None else np.array(xy, dtype=np.float32)
    rows.append(row)

    writer.write(frame)
    frame_idx += 1

writer.release()

frame_df = pd.DataFrame(rows)
frame_df["estimated_release_frame"] = None
right_landing_idx, left_landing_idx = stride_landings(frame_df)
print_stride_report(frame_df, right_landing_idx, left_landing_idx)
print_arm_straightness_report(frame_df)
print_front_leg_brace_report(frame_df, left_landing_idx)
frame_df.to_csv(CSV_OUT, index=False)

print(f"Saved video: {VIDEO_OUT}")
print(f"Saved CSV: {CSV_OUT}")
