"""Payload assembly against the exact field names the NextXI renderer parses.

The renderer contract (components/batting-report.tsx / bowling-report.tsx):
- batting detection key: `shots` array; per shot the UI reads
  frames.swing_peak, head.max_head_movement_cm, head.head_movement_label,
  head.head_over_knee_label, balance.balance_label, swing.swing_label,
  front_foot_stride.stride_length_cm, back_foot_depth.depth_cm,
  trigger.gap_to_swing_sec, plus consistency.*_cv and calibration.height_cm.
- bowling detection key: `delivery` object with front_knee_brace, stride,
  release, events.

The session consistency page (nextxi lib/session-consistency.ts) additionally
pools fraction-of-height scalars across a session's videos: per shot
front_foot_stride.stride_length_frac_height, back_foot_depth.depth_frac_height
and head.head_stability_frac_height; per delivery stride.length_frac_height
and release.height_frac_height. Like the cm fields, they exist only with
calibration.
"""

import numpy as np

from cricket_analysis.batting import _shot_payload
from cricket_analysis.batting_metrics import batting_consistency_report
from cricket_analysis.bowling import _release_payload, _stride_payload
from cricket_analysis.run_one import jsonable

RENDERER_CONSISTENCY_FIELDS = [
    "stride_length_cv",
    "backlift_height_cv",
    "swing_straightness_mean_cv",
    "trigger_duration_cv",
    "trigger_gap_cv",
    "head_stability_frac_height_cv",
    "stance_ratio_cv",
]


def _metrics(**overrides):
    base = {
        "setup_stance_width": 100.0,
        "max_head_movement": 0.10,
        "head_stability": 0.05,
        "head_over_knee_score": 0.20,
        "trigger_duration_sec": 0.30,
        "trigger_to_swing_gap_sec": 0.20,
        "trigger_energy_area": 1.0,
        "trigger_energy_peak": 2.0,
        "stride_length_norm": 1.2,
        "stride_length_px": 120.0,
        "stride_dx_norm": 1.0,
        "stride_dy_norm": 0.2,
        "stride_angle_deg": 10.0,
        "back_foot_depth_px": 40.0,
        "head_inside_base": True,
        "hip_inside_base": True,
        "head_base_offset_norm": 0.1,
        "hip_base_offset_norm": 0.1,
        "backlift_height_norm": 0.8,
        "backlift_height_px": 80.0,
        "swing_straightness_mean": 0.08,
        "swing_straightness_max": 0.15,
        "setup_shoulder_width": 80.0,
        "stance_to_shoulder_ratio": 1.25,
        "balance_label": "good",
        "swing_label": "good",
    }
    base.update(overrides)
    return base


EVENT = {
    "trigger_start": 40,
    "trigger_end": 58,
    "swing_start": 70,
    "swing_peak": 82,
    "swing_end": 96,
}

CALIBRATION = {"height_cm": 175.0, "px_per_cm": 5.0}


def test_shot_payload_has_renderer_fields_with_calibration():
    shot = jsonable(_shot_payload(_metrics(), EVENT, CALIBRATION))

    assert shot["frames"]["swing_peak"] == 82
    # px -> cm at 5 px/cm.
    assert shot["front_foot_stride"]["stride_length_cm"] == 24.0
    assert shot["back_foot_depth"]["depth_cm"] == 8.0
    # max_head_movement is stance-width units: 0.10 * 100 px = 10 px = 2 cm.
    assert shot["head"]["max_head_movement_cm"] == 2.0
    assert shot["head"]["head_movement_label"] == "good"
    assert shot["head"]["head_over_knee_label"] == "good"
    assert shot["balance"]["balance_label"] == "good"
    # The offsets behind the label, so the platform can score balance on a
    # continuous scale (nextxi lib/report-scores.ts).
    assert shot["balance"]["head_base_offset_norm"] == 0.1
    assert shot["balance"]["hip_base_offset_norm"] == 0.1
    assert shot["balance"]["worst_base_offset_norm"] == 0.1
    assert shot["swing"]["swing_label"] == "good"
    # swing_straightness_mean is in stance-width units like max_head_movement:
    # 0.08 * 100 px = 8 px = 1.6 cm.
    assert shot["swing"]["swing_deviation_cm"] == 1.6
    assert shot["trigger"]["gap_to_swing_sec"] == 0.20
    assert shot["swing"]["backlift_height_cm"] == 16.0
    # Fractions of standing height (875 px at 175 cm * 5 px/cm) — the session
    # consistency scalars.
    assert shot["front_foot_stride"]["stride_length_frac_height"] == 0.1371
    assert shot["back_foot_depth"]["depth_frac_height"] == 0.0457
    # head_stability 0.05 * stance width 100 px = 5 px — the same px basis as
    # the head_stability_frac_height_cv consistency key.
    assert shot["head"]["head_stability_frac_height"] == 0.0057


def test_shot_payload_degrades_without_calibration():
    shot = jsonable(_shot_payload(_metrics(), EVENT, None))

    # No cm or frac-of-height fields, but normalized measurements and labels
    # survive.
    assert "stride_length_cm" not in shot["front_foot_stride"]
    assert "stride_length_frac_height" not in shot["front_foot_stride"]
    assert shot["front_foot_stride"]["stride_length_norm"] == 1.2
    assert "depth_cm" not in shot["back_foot_depth"]
    assert "depth_frac_height" not in shot["back_foot_depth"]
    assert "head_stability_frac_height" not in shot["head"]
    assert "swing_deviation_cm" not in shot["swing"]
    assert shot["head"]["head_movement_label"] == "good"
    # Normalised balance offsets don't need calibration.
    assert shot["balance"]["worst_base_offset_norm"] == 0.1


def test_balance_offsets_drop_when_unmeasured():
    shot = jsonable(_shot_payload(_metrics(head_base_offset_norm=None, hip_base_offset_norm=0.3),
                                  EVENT, CALIBRATION))
    assert "head_base_offset_norm" not in shot["balance"]
    assert shot["balance"]["hip_base_offset_norm"] == 0.3
    # The worst offset needs both, like the label does.
    assert "worst_base_offset_norm" not in shot["balance"]


def test_unknown_labels_are_dropped():
    shot = jsonable(_shot_payload(_metrics(balance_label="unknown", swing_label="unknown",
                                           max_head_movement=None, head_over_knee_score=None),
                                  EVENT, CALIBRATION))
    # The renderer treats anything but good/ok/needs work as absent; we drop
    # them so the raw payload doesn't leak "unknown" rows.
    assert "balance_label" not in shot["balance"]
    assert "swing_label" not in shot["swing"]
    assert "head_movement_label" not in shot["head"]


def test_consistency_report_covers_renderer_fields():
    shots = [
        _metrics(),
        _metrics(stride_length_norm=1.3, trigger_duration_sec=0.35,
                 swing_straightness_mean=0.10, head_stability=0.06,
                 backlift_height_norm=0.9, stance_to_shoulder_ratio=1.3,
                 trigger_to_swing_gap_sec=0.25),
    ]
    consistency = batting_consistency_report(shots)
    for field in RENDERER_CONSISTENCY_FIELDS:
        assert field in consistency, field
        assert consistency[field] is not None, field
        assert consistency[field] >= 0.0


def test_bowling_stride_and_release_have_frac_height_with_calibration():
    stride = jsonable(_stride_payload(250.0, 0.12, CALIBRATION))
    assert stride == {
        "length_px": 250.0,
        "length_cm": 50.0,
        # 250 px of the 875-px standing height.
        "length_frac_height": 0.2857,
        "time_sec": 0.12,
    }

    release = jsonable(_release_payload(700.0, CALIBRATION))
    assert release == {
        "height_px": 700.0,
        "height_cm": 140.0,
        "height_frac_height": 0.8,
    }


def test_bowling_stride_and_release_degrade_without_calibration():
    # Only the raw px measurements survive; cm and frac-of-height drop out.
    assert jsonable(_stride_payload(250.0, None, None)) == {"length_px": 250.0}
    assert jsonable(_release_payload(700.0, None)) == {"height_px": 700.0}


def test_jsonable_strips_numpy_and_nan():
    payload = {
        "a": np.float64(1.5),
        "b": np.bool_(True),
        "c": float("nan"),
        "d": [np.int32(3), float("inf")],
        "e": {"nested": np.float32(2.0)},
    }
    clean = jsonable(payload)
    assert clean == {"a": 1.5, "b": True, "c": None, "d": [3, None], "e": {"nested": 2.0}}
    assert isinstance(clean["a"], float) and not hasattr(clean["a"], "dtype")
