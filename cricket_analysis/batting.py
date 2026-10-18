"""Batting analysis: video in, report payload out.

The per-frame extraction loop is ported from analyze-batting.py with three
mechanical changes: it's a function (no module globals), it draws nothing
(headless), and the front/back side follows the batter's handedness instead of
assuming a right-hander. The payload matches what the NextXI renderer parses
(components/batting-report.tsx): a `shots` array with labelled judgements and
cm measurements, plus cross-shot `consistency` CVs.
"""

import numpy as np
import pandas as pd
import cv2

from cricket_analysis.batting_metrics import (
    _head_stability_px,
    batting_consistency_report,
    batting_metrics_for_event,
    segment_shots,
)
from cricket_analysis.calibration import estimate_px_per_cm, to_cm, to_frac_height
from cricket_analysis.common import finite_float, midpoint, point_distance, score_label
from cricket_analysis.models import BAT_WEIGHTS, POSE_WEIGHTS, load_model
from cricket_analysis.tracking import PointKalmanTracker, get_visible_keypoint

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
BAT_TARGET_CLASSES = ["bat-tip", "cricket-bat"]

# Detection-coverage floors below which we refuse to score the clip rather
# than present inferred trajectories as measurements. Provisional values —
# chosen so the one real reference clip (34% bat detection, docs/MODEL-STATUS.md)
# passes while clips the detectors barely see do not. Revisit after the
# 40-player data collection.
POSE_COVERAGE_FLOOR = 0.50
BAT_COVERAGE_FLOOR = 0.15


def _side_keys(handedness):
    """A right-hand batter stands side-on with the LEFT side as the front
    (nearer the bowler); a left-hander mirrors that. The prototype hardcoded
    the right-hander case."""
    handedness = (handedness or "right").lower()
    if handedness not in ("right", "left"):
        raise ValueError(f"handedness must be 'right' or 'left', got {handedness!r}")
    if handedness == "right":
        return {
            "front_knee": "left_knee",
            "front_foot": "left_ankle",
            "back_foot": "right_ankle",
            # Bottom-hand elbow, used to orient the bat polygon fallback.
            "elbow": "right_elbow",
        }
    return {
        "front_knee": "right_knee",
        "front_foot": "right_ankle",
        "back_foot": "left_ankle",
        "elbow": "left_elbow",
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


def _detection_center(detections, idx):
    if hasattr(detections, "xywhr") and detections.xywhr is not None:
        xywhr = detections.xywhr.cpu().numpy()
        return np.array([xywhr[idx][0], xywhr[idx][1]], dtype=np.float32)

    xyxy = detections.xyxy.cpu().numpy()
    x1, y1, x2, y2 = xyxy[idx]
    return np.array([(x1 + x2) / 2, (y1 + y2) / 2], dtype=np.float32)


def _detection_polygon(detections, idx):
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


def _find_bat_points(bat_model, frame):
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
            "xy": _detection_center(detections, best_idx),
            "polygon": _detection_polygon(detections, best_idx),
            "conf": float(detections.conf[best_idx].item()),
        }

    return bat_points


def _bat_tip_fallback_from_polygon(polygon, elbow_xy):
    distances = np.linalg.norm(polygon - elbow_xy, axis=1)
    furthest_indices = np.argsort(distances)[-2:]
    return np.mean(polygon[furthest_indices], axis=0)


def _velocity_components(current_xy, previous_xy, fps):
    if current_xy is None or previous_xy is None:
        return None, None, None

    velocity = (current_xy - previous_xy) * fps
    speed = float(np.linalg.norm(velocity))
    return float(velocity[0]), float(velocity[1]), speed


def _bat_angle_degrees(polygon):
    if polygon is None:
        return None

    edge_vectors = []
    for idx in range(4):
        edge_vectors.append(polygon[(idx + 1) % 4] - polygon[idx])

    longest_edge = max(edge_vectors, key=lambda edge: np.linalg.norm(edge))
    return float(np.degrees(np.arctan2(longest_edge[1], longest_edge[0])))


def extract_batting_frames(video_path, handedness="right"):
    """Run pose + bat detection over every frame; return (frame_df, video_info)."""
    info = _video_info(video_path)
    fps = info["fps"]
    frame_size = (info["width"], info["height"])
    sides = _side_keys(handedness)

    pose_model = load_model(POSE_WEIGHTS)
    bat_model = load_model(BAT_WEIGHTS)

    head_tracker = PointKalmanTracker(
        fps=fps,
        process_noise=45.0,
        measurement_noise=90.0,
        frame_size=frame_size,
    )
    bat_tip_tracker = PointKalmanTracker(
        fps=fps,
        process_noise=140.0,
        measurement_noise=70.0,
        frame_size=frame_size,
    )
    body_trackers = {
        key: PointKalmanTracker(
            fps=fps,
            process_noise=80.0,
            measurement_noise=90.0,
            frame_size=frame_size,
        )
        for key in BODY_KPTS
    }

    rows = []
    frame_idx = 0
    previous_bat_tip_xy = None
    previous_front_foot_xy = None
    previous_back_foot_xy = None
    previous_hand_mid_xy = None

    for result in pose_model.predict(
        source=str(video_path),
        stream=True,
        verbose=False
    ):
        frame = result.orig_img
        bat_points = _find_bat_points(bat_model, frame)

        measurement_xy = None
        measurement_conf = 0.0
        detection_method = "none"
        body_points = {
            key: {"xy": None, "conf": 0.0}
            for key in BODY_KPTS
        }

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
        bottom_elbow_xy = body_points[sides["elbow"]]["xy"]

        if raw_bat_tip is not None:
            bat_tip_measurement = raw_bat_tip["xy"]
            bat_tip_measurement_conf = float(raw_bat_tip["conf"])
            bat_tip_source = "detected"
        elif raw_cricket_bat is not None and bottom_elbow_xy is not None:
            bat_tip_measurement = _bat_tip_fallback_from_polygon(
                raw_cricket_bat["polygon"],
                bottom_elbow_xy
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

        left_shoulder_xy = tracked_body_points["left_shoulder"]["xy"]
        right_shoulder_xy = tracked_body_points["right_shoulder"]["xy"]
        left_hip_xy = tracked_body_points["left_hip"]["xy"]
        right_hip_xy = tracked_body_points["right_hip"]["xy"]
        left_wrist_xy = tracked_body_points["left_wrist"]["xy"]
        right_wrist_xy = tracked_body_points["right_wrist"]["xy"]
        front_knee_xy = tracked_body_points[sides["front_knee"]]["xy"]
        front_foot_xy = tracked_body_points[sides["front_foot"]]["xy"]
        back_foot_xy = tracked_body_points[sides["back_foot"]]["xy"]

        shoulder_midpoint_xy = midpoint(left_shoulder_xy, right_shoulder_xy)
        hip_midpoint_xy = midpoint(left_hip_xy, right_hip_xy)
        hand_midpoint_xy = midpoint(left_wrist_xy, right_wrist_xy)
        stance_width = point_distance(front_foot_xy, back_foot_xy)
        body_scale = point_distance(shoulder_midpoint_xy, hip_midpoint_xy)

        if body_scale is None or body_scale < 20:
            body_scale = stance_width

        bat_angle_deg = _bat_angle_degrees(bat_polygon)

        cricket_bat_center = None
        if bat_polygon is not None:
            cricket_bat_center = np.mean(bat_polygon, axis=0)

        bat_tip_vx, bat_tip_vy, bat_tip_speed = _velocity_components(
            tracked_bat_tip,
            previous_bat_tip_xy,
            fps
        )
        front_foot_vx, front_foot_vy, front_foot_speed = _velocity_components(
            front_foot_xy,
            previous_front_foot_xy,
            fps
        )
        back_foot_vx, back_foot_vy, back_foot_speed = _velocity_components(
            back_foot_xy,
            previous_back_foot_xy,
            fps
        )
        hand_vx, hand_vy, hand_speed = _velocity_components(
            hand_midpoint_xy,
            previous_hand_mid_xy,
            fps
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
            "front_knee_conf": float(tracked_body_points[sides["front_knee"]]["conf"]),
            "front_foot_x": None if front_foot_xy is None else float(front_foot_xy[0]),
            "front_foot_y": None if front_foot_xy is None else float(front_foot_xy[1]),
            "front_foot_conf": float(tracked_body_points[sides["front_foot"]]["conf"]),
            "back_foot_x": None if back_foot_xy is None else float(back_foot_xy[0]),
            "back_foot_y": None if back_foot_xy is None else float(back_foot_xy[1]),
            "back_foot_conf": float(tracked_body_points[sides["back_foot"]]["conf"]),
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

        frame_idx += 1

    info["frame_count"] = frame_idx
    return pd.DataFrame(rows), info


def batting_coverage(frame_df):
    """Per-clip detection coverage — the honesty gate (docs/MODEL-STATUS.md)."""
    total = len(frame_df)
    if total == 0:
        return {
            "pose_frac": 0.0,
            "bat_detected_frac": 0.0,
            "bat_inferred_frac": 0.0,
            "scored": False,
        }

    source = frame_df["bat_tip_source"].fillna("").astype(str)
    pose_frac = float((frame_df["detection_method"] == "head_keypoints").mean())
    bat_detected_frac = float(source.eq("detected").mean())
    bat_inferred_frac = float(source.eq("fallback_from_bat_polygon").mean())

    return {
        "pose_frac": round(pose_frac, 3),
        "bat_detected_frac": round(bat_detected_frac, 3),
        "bat_inferred_frac": round(bat_inferred_frac, 3),
        "scored": bool(
            pose_frac >= POSE_COVERAGE_FLOOR and bat_detected_frac >= BAT_COVERAGE_FLOOR
        ),
    }


def _batting_calibration(frame_df, height_cm):
    if len(frame_df) == 0:
        return None
    ankle_y = pd.concat(
        [
            pd.to_numeric(frame_df.get("front_foot_y"), errors="coerce"),
            pd.to_numeric(frame_df.get("back_foot_y"), errors="coerce"),
        ],
        axis=1,
    ).max(axis=1)
    # Only frames where head and both ankles came from confident direct
    # detections — never Kalman extrapolation.
    valid = (
        (frame_df["detection_method"] == "head_keypoints")
        & (pd.to_numeric(frame_df["front_foot_conf"], errors="coerce") >= KPT_CONF_THRESHOLD)
        & (pd.to_numeric(frame_df["back_foot_conf"], errors="coerce") >= KPT_CONF_THRESHOLD)
    )
    return estimate_px_per_cm(frame_df["raw_head_y"], ankle_y, valid, height_cm)


def _label_or_none(label):
    """The renderer treats anything but good/ok/needs work as absent."""
    return label if label in ("good", "ok", "needs work") else None


def _shot_payload(metrics, event, calibration):
    stance_width = metrics.get("setup_stance_width")

    def stance_units_to_cm(value_norm, decimals=1):
        if value_norm is None or stance_width is None:
            return None
        return to_cm(value_norm * stance_width, calibration, decimals)

    def stance_units_to_frac_height(value_norm):
        if value_norm is None or stance_width is None:
            return None
        return to_frac_height(value_norm * stance_width, calibration)

    head = {
        "max_head_movement_cm": stance_units_to_cm(metrics.get("max_head_movement")),
        "max_head_movement_norm": finite_float(metrics.get("max_head_movement")),
        "head_stability_norm": finite_float(metrics.get("head_stability")),
        # Fraction of standing height — the session consistency page pools
        # these across a session's videos (nextxi lib/session-consistency.ts).
        # Same px basis as the head_stability_frac_height_cv consistency key.
        "head_stability_frac_height": to_frac_height(_head_stability_px(metrics), calibration),
        "max_head_movement_frac_height": stance_units_to_frac_height(metrics.get("max_head_movement")),
        "head_over_knee_norm": finite_float(metrics.get("head_over_knee_score")),
        # Thresholds as in the prototype's report printer (provenance still
        # open — docs/MODEL-STATUS.md Q7).
        "head_movement_label": _label_or_none(
            score_label(metrics.get("max_head_movement"), 0.15, 0.30)
        ),
        "head_over_knee_label": _label_or_none(
            score_label(metrics.get("head_over_knee_score"), 0.25, 0.50)
        ),
    }

    front_foot_stride = {
        "stride_length_cm": to_cm(metrics.get("stride_length_px"), calibration),
        "stride_length_frac_height": to_frac_height(metrics.get("stride_length_px"), calibration),
        "stride_length_norm": finite_float(metrics.get("stride_length_norm")),
        "stride_angle_deg": finite_float(metrics.get("stride_angle_deg")),
    }

    back_foot_depth = {
        "depth_cm": to_cm(metrics.get("back_foot_depth_px"), calibration),
        "depth_frac_height": to_frac_height(metrics.get("back_foot_depth_px"), calibration),
    }

    # The offsets behind balance_label (batting_metrics_for_event scores the
    # worse of the two against 0.25 / 0.40), so the platform can score balance
    # on a continuous scale instead of only the three-way label.
    head_offset = finite_float(metrics.get("head_base_offset_norm"))
    hip_offset = finite_float(metrics.get("hip_base_offset_norm"))
    balance = {
        "head_inside_base": metrics.get("head_inside_base"),
        "hip_inside_base": metrics.get("hip_inside_base"),
        "head_base_offset_norm": head_offset,
        "hip_base_offset_norm": hip_offset,
        "worst_base_offset_norm": (
            None if head_offset is None or hip_offset is None else max(head_offset, hip_offset)
        ),
        "balance_label": _label_or_none(metrics.get("balance_label")),
    }

    trigger = {
        "duration_sec": finite_float(metrics.get("trigger_duration_sec")),
        "gap_to_swing_sec": finite_float(metrics.get("trigger_to_swing_gap_sec")),
    }

    swing = {
        "swing_straightness_mean": finite_float(metrics.get("swing_straightness_mean")),
        # The same deviation in real units — swing_straightness_mean is in
        # setup-stance-width units, like max_head_movement.
        "swing_deviation_cm": stance_units_to_cm(metrics.get("swing_straightness_mean")),
        "swing_label": _label_or_none(metrics.get("swing_label")),
        "backlift_height_cm": to_cm(metrics.get("backlift_height_px"), calibration),
        "backlift_height_norm": finite_float(metrics.get("backlift_height_norm")),
    }

    frames = {
        key: (None if event.get(key) is None else int(event[key]))
        for key in ("trigger_start", "trigger_end", "swing_start", "swing_peak", "swing_end")
    }

    return {
        "frames": frames,
        "head": _drop_none(head),
        "front_foot_stride": _drop_none(front_foot_stride),
        "back_foot_depth": _drop_none(back_foot_depth),
        "balance": _drop_none(balance),
        "trigger": _drop_none(trigger),
        "swing": _drop_none(swing),
    }


def _drop_none(mapping):
    return {key: value for key, value in mapping.items() if value is not None}


def analyze_batting(video_path, *, height_cm=None, handedness="right"):
    """Analyze a batting clip and return the report payload dict.

    height_cm enables pixel-to-cm calibration (the platform always has it);
    without it the payload carries normalized measurements only.
    """
    frame_df, info = extract_batting_frames(video_path, handedness=handedness)
    coverage = batting_coverage(frame_df)
    calibration = _batting_calibration(frame_df, height_cm)

    payload = {
        "video": info,
        "coverage": coverage,
        "handedness": handedness,
        "shots": [],
        "consistency": {},
    }
    if calibration is not None:
        payload["calibration"] = calibration

    # Honesty gate: below the coverage floor the trajectories are mostly
    # Kalman guesses, so we decline to score rather than fabricate certainty.
    # The renderer shows "didn't detect a clear batting shot" for empty shots.
    if not coverage["scored"]:
        return payload

    frame_size = (info["width"], info["height"])
    events, frame_df = segment_shots(frame_df, info["fps"], frame_size)
    if len(events) == 0:
        return payload

    metrics_by_shot = [
        batting_metrics_for_event(frame_df, event, info["fps"])
        for event in events
    ]

    payload["shots"] = [
        _shot_payload(metrics, event, calibration)
        for metrics, event in zip(metrics_by_shot, events)
    ]
    payload["consistency"] = _drop_none(batting_consistency_report(metrics_by_shot))
    return payload
