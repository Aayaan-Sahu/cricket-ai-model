"""Batting shot segmentation and per-shot metrics.

Ported from analyze-batting.py with two mechanical changes only:
- `fps` and `frame_size` are parameters instead of module globals, and
- helpers moved to cricket_analysis.common.

The metric math and every threshold are byte-for-byte the prototype's. The
threshold provenance question (docs/MODEL-STATUS.md section 1, Q7) is still
open — do not tune numbers here without recording where the new ones come from.
"""

import numpy as np
import pandas as pd

from cricket_analysis.common import (
    angle_speed_from_degrees,
    cv,
    filled_xy,
    finite_float,
    median_point,
    median_value,
    metric_value,
    numeric_series,
    point_at,
    robust_threshold,
    robust_z_nonnegative,
    safe_ratio,
    score_label,
    xy_speed,
    zero_series,
)
from cricket_analysis.tracking import smooth_signal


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
        "stride_length_px",
        "stride_dx_norm",
        "stride_dy_norm",
        "stride_angle_deg",
        "back_foot_depth_px",
        "head_inside_base",
        "hip_inside_base",
        "head_base_offset_norm",
        "hip_base_offset_norm",
        "backlift_height_norm",
        "backlift_height_px",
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
        metrics["stride_length_px"] = finite_float(np.linalg.norm(stride))
        metrics["stride_length_norm"] = safe_ratio(np.linalg.norm(stride), setup_stance_width)
        metrics["stride_dx_norm"] = safe_ratio(stride[0], setup_stance_width)
        metrics["stride_dy_norm"] = safe_ratio(stride[1], setup_stance_width)
        metrics["stride_angle_deg"] = finite_float(np.degrees(np.arctan2(stride[1], stride[0])))

    # Back-foot movement from setup to contact — the renderer's "Back foot"
    # stat. Not in the prototype; same construction as the stride above.
    setup_back_foot = median_point(df, setup, "back_foot_x", "back_foot_y")
    contact_back_foot_point = point_at(df, contact_idx, "back_foot_x", "back_foot_y")
    if setup_back_foot is not None and contact_back_foot_point is not None:
        metrics["back_foot_depth_px"] = finite_float(
            np.linalg.norm(contact_back_foot_point - setup_back_foot)
        )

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
                metrics["backlift_height_px"] = finite_float(abs(hand_top[1] - bat_tip_top[1]))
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


def _head_stability_px(metric):
    """head_stability is stored in stance-width units; recover pixels so the
    cross-shot CV isn't distorted by per-shot stance-width differences. Any
    constant divisor (like player height) cancels out of a CV, so this equals
    the CV of head stability as a fraction of height. Also the px basis for
    the per-shot head_stability_frac_height field (batting._shot_payload), so
    the field and this CV agree."""
    stability = metric.get("head_stability")
    stance_width = metric.get("setup_stance_width")
    if stability is None or stance_width is None:
        return None
    return stability * stance_width


def batting_consistency_report(metrics):
    metrics = list(metrics)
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
        # Shot-to-shot spread of within-shot head jitter. The renderer reads
        # this as "Head stability".
        "head_stability_frac_height_cv": cv(_head_stability_px(metric) for metric in metrics),
    }


def body_scale_series(df, frame_size):
    width, height = frame_size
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
        fallback = max(50.0, 0.15 * max(width, height))

    return scale.fillna(fallback).clip(lower=20.0)


def add_motion_features(df, fps, frame_size):
    df = df.copy()

    bat_tip_speed_smooth = smooth_signal(numeric_series(df, "bat_tip_speed"), window=7)
    hand_speed_smooth = smooth_signal(numeric_series(df, "hand_speed"), window=7)
    body_scale = body_scale_series(df, frame_size)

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


def add_trigger_features(df, fps, frame_size):
    df = df.copy()

    scale = body_scale_series(df, frame_size)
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


def append_non_overlapping_event(events, event, energy):
    if len(events) == 0 or event["swing_start"] > events[-1]["swing_end"]:
        events.append(event)
        return

    previous_event = events[-1]
    if energy[event["swing_peak"]] > energy[previous_event["swing_peak"]]:
        events[-1] = event


def segment_shots(df, fps, frame_size):
    if len(df) == 0:
        return [], df

    df = add_motion_features(df, fps, frame_size)
    df = add_trigger_features(df, fps, frame_size)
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
