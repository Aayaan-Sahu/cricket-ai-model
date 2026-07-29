"""Bowling analysis: video in, report payload out.

The extraction loop is ported from analyze-bowling.py, headless, with the
bowling arm parameterized by handedness (the prototype assumed a right-arm
bowler with a left front leg). Each video is treated as a single delivery —
consistency across deliveries lives on the platform's session page. The
payload matches components/bowling-report.tsx: a `delivery` object with the
front-knee brace, stride/release measurements, and key-moment timestamps.
"""

import numpy as np
import pandas as pd
import cv2

from cricket_analysis.bowling_metrics import (
    arm_horizontal_start_idx,
    arm_metrics,
    arm_straightness_metrics,
    clean_lower_body_pose,
    estimated_release_idx,
    front_leg_brace_metrics,
    landing_point,
    stride_landings,
)
from cricket_analysis.calibration import estimate_px_per_cm, to_cm, to_frac_height
from cricket_analysis.common import joint_angle_deg
from cricket_analysis.models import BALL_WEIGHTS, POSE_WEIGHTS, load_model
from cricket_analysis.tracking import PointKalmanTracker, get_visible_keypoint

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

# Same rationale as batting: below this pose coverage the delivery is mostly
# extrapolation, so we decline to measure. Provisional floor.
POSE_COVERAGE_FLOOR = 0.50


def _sides(handedness):
    """A right-arm bowler lands on the LEFT front leg (and mirror-image for a
    left-armer). The back foot is on the bowling-arm side."""
    handedness = (handedness or "right").lower()
    if handedness not in ("right", "left"):
        raise ValueError(f"handedness must be 'right' or 'left', got {handedness!r}")
    arm = handedness
    front = "left" if arm == "right" else "right"
    return {
        "arm": arm,
        "front": front,
        "back_ankle": f"{arm}_ankle",
        "front_ankle": f"{front}_ankle",
        "wrist_y_col": f"{arm}_wrist_y",
    }


def _video_info(video_path):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    if fps is None or fps <= 1:
        fps = 30.0

    return {"fps": float(fps), "width": width, "height": height, "frame_count": frame_count}


def _head_measurement(kpts, box):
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


def _detect_best_ball_box(ball_model, frame):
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


def _point_speed(current_xy, previous_xy, fps):
    if current_xy is None or previous_xy is None:
        return None

    return float(np.linalg.norm(current_xy - previous_xy) * fps)


def extract_bowling_frames(video_path, handedness="right"):
    """Run pose + ball detection over every frame; return (frame_df, video_info)."""
    info = _video_info(video_path)
    fps = info["fps"]
    frame_size = (info["width"], info["height"])
    sides = _sides(handedness)

    pose_model = load_model(POSE_WEIGHTS)
    ball_model = load_model(BALL_WEIGHTS)

    head_tracker = PointKalmanTracker(
        fps=fps,
        process_noise=45.0,
        measurement_noise=90.0,
        frame_size=frame_size,
    )
    arm_trackers = {
        key: PointKalmanTracker(
            fps=fps,
            process_noise=80.0,
            measurement_noise=90.0,
            frame_size=frame_size,
        )
        for key in ARM_KPTS
    }
    foot_trackers = {
        key: PointKalmanTracker(
            fps=fps,
            process_noise=80.0,
            measurement_noise=90.0,
            frame_size=frame_size,
        )
        for key in FOOT_KPTS
    }
    lower_body_trackers = {
        key: PointKalmanTracker(
            fps=fps,
            process_noise=80.0,
            measurement_noise=90.0,
            frame_size=frame_size,
        )
        for key in LOWER_BODY_KPTS
    }

    rows = []
    frame_idx = 0
    previous_feet = {key: None for key in FOOT_KPTS}

    for result in pose_model.predict(
        source=str(video_path),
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

                head_xy, head_conf, head_method = _head_measurement(kpts, box)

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

        ball_box = _detect_best_ball_box(ball_model, frame)
        metrics = arm_metrics(tracked_arms, sides["arm"])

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

        for key in LOWER_BODY_KPTS:
            xy = tracked_lower_body[key]
            row[f"{key}_x"] = None if xy is None else float(xy[0])
            row[f"{key}_y"] = None if xy is None else float(xy[1])
            row[f"{key}_conf"] = float(lower_body_points[key]["conf"])

        # Raw knee angle for both legs (front leg is handedness-dependent).
        for side in ("left", "right"):
            row[f"{side}_knee_angle_deg"] = joint_angle_deg(
                tracked_lower_body[f"{side}_hip"],
                tracked_lower_body[f"{side}_knee"],
                tracked_feet[f"{side}_ankle"],
            )

        wrist = tracked_arms[f"{sides['arm']}_wrist"]
        row["ball_wrist_distance"] = (
            None
            if wrist is None or ball_box is None
            else float(np.linalg.norm(np.array([ball_box["x"], ball_box["y"]]) - np.array(wrist, dtype=float)))
        )
        for key in FOOT_KPTS:
            xy = tracked_feet[key]
            row[f"{key}_x"] = None if xy is None else float(xy[0])
            row[f"{key}_y"] = None if xy is None else float(xy[1])
            row[f"{key}_conf"] = float(foot_points[key]["conf"])
            row[f"{key}_speed"] = _point_speed(xy, previous_feet[key], fps)
            previous_feet[key] = None if xy is None else np.array(xy, dtype=np.float32)
        rows.append(row)
        frame_idx += 1

    info["frame_count"] = frame_idx
    return pd.DataFrame(rows), info


def bowling_coverage(frame_df):
    total = len(frame_df)
    if total == 0:
        return {"pose_frac": 0.0, "ball_detected_frac": 0.0, "scored": False}

    pose_frac = float((frame_df["head_method"] == "head_keypoints").mean())
    ball_frac = float(pd.to_numeric(frame_df["ball_conf"], errors="coerce").notna().mean())
    return {
        "pose_frac": round(pose_frac, 3),
        "ball_detected_frac": round(ball_frac, 3),
        "scored": bool(pose_frac >= POSE_COVERAGE_FLOOR),
    }


def _bowling_calibration(frame_df, height_cm):
    if len(frame_df) == 0:
        return None
    ankle_y = pd.concat(
        [
            pd.to_numeric(frame_df.get("left_ankle_y"), errors="coerce"),
            pd.to_numeric(frame_df.get("right_ankle_y"), errors="coerce"),
        ],
        axis=1,
    ).max(axis=1)
    valid = (
        (frame_df["head_method"] == "head_keypoints")
        & (pd.to_numeric(frame_df["left_ankle_conf"], errors="coerce") >= KPT_CONF_THRESHOLD)
        & (pd.to_numeric(frame_df["right_ankle_conf"], errors="coerce") >= KPT_CONF_THRESHOLD)
    )
    return estimate_px_per_cm(frame_df["head_y"], ankle_y, valid, height_cm)


def _time_at(frame_df, idx):
    if idx is None or idx < 0 or idx >= len(frame_df):
        return None
    return round(float(frame_df.iloc[idx]["time_sec"]), 3)


def _release_height_px(frame_df, release_idx, sides):
    """Vertical wrist-above-ground distance at release; ground is the front
    ankle's y at that frame (2D approximation)."""
    if release_idx is None:
        return None
    row = frame_df.iloc[release_idx]
    wrist_y = row.get(sides["wrist_y_col"])
    front = sides["front_ankle"]
    ankle_y = row.get(f"{front}_clean_y")
    if pd.isna(ankle_y):
        ankle_y = row.get(f"{front}_y")
    if pd.isna(wrist_y) or pd.isna(ankle_y):
        return None
    height_px = float(ankle_y) - float(wrist_y)
    return height_px if height_px > 0 else None


def _drop_none(mapping):
    return {key: value for key, value in mapping.items() if value is not None}


def _stride_payload(stride_px, time_sec, calibration):
    """Delivery-stride block. length_frac_height is the fraction-of-height
    copy the session consistency page pools across a session's deliveries
    (nextxi lib/session-consistency.ts)."""
    return _drop_none({
        "length_px": round(stride_px, 1),
        "length_cm": to_cm(stride_px, calibration),
        "length_frac_height": to_frac_height(stride_px, calibration),
        "time_sec": time_sec,
    })


def _release_payload(release_height_px, calibration):
    """Release block from the wrist-above-ground measurement; the frac-height
    copy pools on the session page like the stride's."""
    return _drop_none({
        "height_px": round(release_height_px, 1),
        "height_cm": to_cm(release_height_px, calibration),
        "height_frac_height": to_frac_height(release_height_px, calibration),
    })


def analyze_bowling(video_path, *, height_cm=None, handedness="right"):
    """Analyze a single-delivery bowling clip; return the report payload dict.

    The session consistency page also lists delivery.run_up.distance_frac_height
    and delivery.follow_through.distance_frac_height; the pipeline doesn't
    measure a run-up or follow-through yet, so those blocks have no producer
    and are never emitted.
    """
    sides = _sides(handedness)
    frame_df, info = extract_bowling_frames(video_path, handedness=handedness)
    coverage = bowling_coverage(frame_df)
    calibration = _bowling_calibration(frame_df, height_cm)

    payload = {
        "video": info,
        "coverage": coverage,
        "handedness": handedness,
        "delivery": {},
    }
    if calibration is not None:
        payload["calibration"] = calibration

    # Honesty gate — an empty delivery renders as "couldn't measure this
    # delivery clearly" rather than fabricated numbers.
    if not coverage["scored"] or frame_df.empty:
        return payload

    frame_df = clean_lower_body_pose(frame_df, info["fps"])
    back_landing_idx, front_landing_idx = stride_landings(
        frame_df, sides["back_ankle"], sides["front_ankle"]
    )

    horizontal_idx, _horizontal_error = arm_horizontal_start_idx(
        frame_df, sides["wrist_y_col"]
    )
    release_idx = (
        estimated_release_idx(frame_df, horizontal_idx, sides["wrist_y_col"])
        if horizontal_idx is not None
        else None
    )

    stride = {}
    back_point = landing_point(frame_df, back_landing_idx, sides["back_ankle"])
    front_point = landing_point(frame_df, front_landing_idx, sides["front_ankle"])
    if back_point is not None and front_point is not None:
        stride_px = float(np.linalg.norm(front_point - back_point))
        stride_time_sec = (
            None
            if back_landing_idx is None or front_landing_idx is None
            else round((front_landing_idx - back_landing_idx) / info["fps"], 3)
        )
        stride = _stride_payload(stride_px, stride_time_sec, calibration)

    release = {}
    release_height_px = _release_height_px(frame_df, release_idx, sides)
    if release_height_px is not None:
        release = _release_payload(release_height_px, calibration)

    brace = front_leg_brace_metrics(
        frame_df, front_landing_idx, release_idx, sides["front"]
    )
    arm = (
        arm_straightness_metrics(frame_df, release_idx, horizontal_idx)
        if release_idx is not None
        else None
    )

    events = _drop_none({
        "back_foot_landing_time_sec": _time_at(frame_df, back_landing_idx),
        "front_foot_landing_time_sec": _time_at(frame_df, front_landing_idx),
        "release_time_sec": _time_at(frame_df, release_idx),
    })

    delivery = {}
    if brace:
        delivery["front_knee_brace"] = brace
    if stride:
        delivery["stride"] = stride
    if release:
        delivery["release"] = release
    if arm:
        delivery["arm"] = arm
    if events:
        delivery["events"] = events

    payload["delivery"] = delivery
    return payload
