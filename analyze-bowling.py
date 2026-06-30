import cv2
import numpy as np
from ultralytics import YOLO

from utils import PointKalmanTracker


VIDEO_IN = "videos/three-short.mp4"
VIDEO_OUT = "bowling_tracked.mp4"

HEAD_KPTS = [0, 1, 2, 3, 4]
ARM_KPTS = {
    "left_shoulder": 5,
    "left_elbow": 7,
    "left_wrist": 9,
    "right_shoulder": 6,
    "right_elbow": 8,
    "right_wrist": 10,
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
}
ARM_LINES = [
    ("left_shoulder", "left_elbow"),
    ("left_elbow", "left_wrist"),
    ("right_shoulder", "right_elbow"),
    ("right_elbow", "right_wrist"),
]


def get_visible_keypoint(kpts, idx):
    x, y, conf = kpts[idx]

    if conf <= KPT_CONF_THRESHOLD:
        return None, float(conf)

    return np.array([x, y], dtype=np.float32), float(conf)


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


pose_model = YOLO("yolo26n-pose.pt")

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
                xy, conf = get_visible_keypoint(kpts, kpt_idx)
                arm_points[key] = {"xy": xy, "conf": conf}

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

    for a_key, b_key in ARM_LINES:
        draw_line(frame, tracked_arms[a_key], tracked_arms[b_key])

    for key, xy in tracked_arms.items():
        draw_point(frame, key, xy)

    draw_point(
        frame,
        "head",
        tracked_head,
        label=f"{head_method} | {kalman_method}",
        radius=8,
    )

    writer.write(frame)

writer.release()

print(f"Saved video: {VIDEO_OUT}")
