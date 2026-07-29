"""Pixel-to-centimetre calibration from the player's known height.

This resolves the open question in nextxi/docs/reports-contract.md: the
platform stores every player's real height (players.height_cm, required at
onboarding), so scale can be recovered from the pose itself — no reference
object in frame, no manual step.

Method
------
The pose head point is the mean of the visible COCO head keypoints (nose,
eyes, ears), which all sit near eye level. Using the classic Drillis & Contini
(1966) body-segment proportions:

    eye height    ~= 0.936 x stature
    ankle height  ~= 0.039 x stature   (malleolus above the ground)

so the vertical head-point-to-ankle extent of an upright person is roughly
(0.936 - 0.039) = 0.897 x stature. We take the 95th percentile of the
per-frame extent across confidently-detected frames as the "most upright"
sample (a batter crouches in stance but stands between balls; a bowler runs
upright), and derive:

    px_per_cm = standing_extent_px / (0.897 x height_cm)

Known limitations (2D estimate, stated so nobody over-trusts it):
- Perspective: valid only around the player's depth plane. Fine for measuring
  the player's own movement; useless for anything at a different depth.
- If the player never stands fully upright in the clip, the extent
  underestimates stature, so cm measurements come out slightly LARGE.
- Camera tilt shrinks the vertical extent, biasing cm measurements large too.

`visible_fraction` (how much of the clip had a full confident head+ankle
detection) ships in the payload so downstream can judge the calibration.
"""

import numpy as np
import pandas as pd

# Drillis & Contini (1966) segment heights as fractions of stature.
EYE_HEIGHT_FRACTION = 0.936
ANKLE_HEIGHT_FRACTION = 0.039
HEAD_TO_ANKLE_FRACTION = EYE_HEIGHT_FRACTION - ANKLE_HEIGHT_FRACTION  # 0.897

# Below this many confidently-detected frames the percentile is noise.
MIN_SAMPLE_FRAMES = 10

# "Most upright" percentile of the per-frame vertical extent.
STANDING_EXTENT_PERCENTILE = 0.95


def estimate_px_per_cm(head_y, ankle_y, valid, height_cm):
    """Estimate the pixel scale of a clip.

    head_y, ankle_y : pd.Series of pixel y-coordinates (image y grows down);
        ankle_y should be the lower (max-y) of the two ankles per frame.
    valid : boolean pd.Series marking frames where both came from confident
        direct detections (never Kalman extrapolation).
    height_cm : the player's real height.

    Returns a calibration dict (px_per_cm, standing_extent_px,
    visible_fraction, sample_frames) or None when the clip doesn't support a
    calibration (too few confident frames, or degenerate geometry).
    """
    if height_cm is None or not np.isfinite(height_cm) or height_cm <= 0:
        return None

    head_y = pd.to_numeric(head_y, errors="coerce")
    ankle_y = pd.to_numeric(ankle_y, errors="coerce")
    valid = valid.fillna(False).astype(bool) & head_y.notna() & ankle_y.notna()

    extents = (ankle_y - head_y)[valid]
    extents = extents[extents > 0]
    total_frames = len(head_y)
    if len(extents) < MIN_SAMPLE_FRAMES or total_frames == 0:
        return None

    standing_extent_px = float(extents.quantile(STANDING_EXTENT_PERCENTILE))
    estimated_stature_px = standing_extent_px / HEAD_TO_ANKLE_FRACTION
    px_per_cm = estimated_stature_px / float(height_cm)
    if not np.isfinite(px_per_cm) or px_per_cm <= 0:
        return None

    return {
        "height_cm": float(height_cm),
        "px_per_cm": round(px_per_cm, 4),
        "standing_extent_px": round(standing_extent_px, 1),
        "visible_fraction": round(len(extents) / total_frames, 3),
        "sample_frames": int(len(extents)),
        "method": "pose_extent_drillis_contini",
    }


def to_cm(value_px, calibration, decimals=1):
    """Convert a pixel measurement to cm, or None without calibration."""
    if value_px is None or calibration is None:
        return None
    px_per_cm = calibration.get("px_per_cm")
    if not px_per_cm:
        return None
    return round(float(value_px) / px_per_cm, decimals)


def to_frac_height(value_px, calibration, decimals=4):
    """Convert a pixel measurement to a fraction of the player's standing
    height (value_px / (height_cm * px_per_cm)), or None without calibration.
    These scale-free scalars are what the platform's session consistency page
    pools across a session's videos (nextxi lib/session-consistency.ts)."""
    if value_px is None or calibration is None:
        return None
    px_per_cm = calibration.get("px_per_cm")
    height_cm = calibration.get("height_cm")
    if not px_per_cm or not height_cm:
        return None
    return round(float(value_px) / (float(px_per_cm) * float(height_cm)), decimals)
