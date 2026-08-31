"""The metrics the pro reference set is built on, and the percentile math.

Shared by `build_reference.py` (which aggregates pro clips into a reference
file) and, later, by the worker (which looks a player's value up in it). Keep
this module import-light: it must not pull in torch/ultralytics.

Only scale-free metrics are listed here, and that is load-bearing. In
`api_batting.compute_px_per_cm`,

    px_per_cm      = standing_extent_px / (height_cm * VISIBLE_FRACTION)
    frac_of_height = (px / px_per_cm) / height_cm
                   = px * VISIBLE_FRACTION / standing_extent_px

so `height_cm` cancels exactly: a `*_frac_height` value does not depend on the
height passed in. We do not know any pro's true height — we are guessing from
public listings — so every metric here is one whose value survives that guess
being wrong. The centimetre fields (`stride_length_cm`, `depth_cm`, ...) do not
survive it and are deliberately absent.

Rendering back into centimetres stays correct: a band arrives in
fraction-of-height units and is multiplied by *the player's own* height, so a
150 cm 14-year-old is compared with a pro on the same scale-free quantity and
sees the band drawn in their own centimetres.

The paths are deliberately the same scalars the platform pools in
`lib/session-consistency.ts` (SESSION_BATTING_METRICS), so a metric's "your
range" and its pro band are computed from identical numbers and cannot disagree.
"""

# key -> (path into one entry of payload["shots"], display unit, direction)
#
# unit "frac_height" means the stored value is a fraction of standing height and
# must be multiplied by the player's height_cm before display.
# unit "stance_widths" / "s" are already scale-free and display as-is.
#
# direction is what the platform uses to decide whether being outside the band
# reads as a fault. "none" means descriptive-only — stride length in particular
# has a *published null* against batting skill, so flagging a "short" stride as
# a fault would invent a target the evidence does not support.
METRICS = {
    "front_foot_stride": {
        "path": ("front_foot_stride", "stride_length_frac_height"),
        "name": "Front-foot stride",
        "short": "Stride",
        "unit": "frac_height",
        "direction": "none",
        "plausible": (0.02, 0.80),
    },
    "back_foot_depth": {
        "path": ("back_foot_depth", "depth_frac_height"),
        "name": "Back-foot depth",
        "short": "Depth",
        "unit": "frac_height",
        "direction": "none",
        "plausible": (0.0, 0.60),
    },
    "head_stability": {
        "path": ("head", "head_stability_frac_height"),
        "name": "Head stability",
        "short": "Head",
        "unit": "frac_height",
        "direction": "lower",
        "plausible": (0.0, 0.35),
    },
    "head_movement": {
        "path": ("head", "max_head_movement_frac_height"),
        "name": "Head movement",
        "short": "Head max",
        "unit": "frac_height",
        "direction": "lower",
        "plausible": (0.0, 0.60),
    },
    "swing_path": {
        "path": ("swing", "swing_straightness_mean"),
        "name": "Swing path",
        "short": "Swing",
        "unit": "stance_widths",
        "direction": "lower",
        "plausible": (0.001, 2.0),
    },
    "backlift_height": {
        "path": ("swing", "backlift_height_norm"),
        "name": "Backlift height",
        "short": "Backlift",
        "unit": "stance_widths",
        "direction": "higher",
        "plausible": (0.10, 3.0),
    },
    "trigger_duration": {
        "path": ("trigger", "duration_sec"),
        "name": "Trigger duration",
        "short": "Trigger",
        "unit": "s",
        "direction": "none",
        "plausible": (0.05, 2.0),
    },
    "trigger_timing": {
        "path": ("trigger", "gap_to_swing_sec"),
        "name": "Trigger timing",
        "short": "Gap",
        "unit": "s",
        "direction": "none",
        "plausible": (0.0, 2.0),
    },
}

# Below this many pro shots we refuse to quote a percentile for a metric: an
# empirical CDF over three points cannot resolve one.
MIN_SHOTS_FOR_PERCENTILE = 4

# A shot with this many implausible values is a mis-detected event, not a shot,
# and every one of its numbers is suspect — drop the whole row rather than the
# offending fields.
MAX_IMPLAUSIBLE_PER_SHOT = 2


def read_path(shot, path):
    """Numeric value at `path` inside one shot dict, or None."""
    node = shot
    for key in path:
        if not isinstance(node, dict):
            return None
        node = node.get(key)
    if isinstance(node, bool) or not isinstance(node, (int, float)):
        return None
    return None if node != node else float(node)   # NaN check without numpy


def quantile(sorted_values, q):
    """Linear-interpolated quantile, matching numpy's default and the
    platform's `lib/session-consistency.ts` so both sides agree."""
    if not sorted_values:
        return None
    if len(sorted_values) == 1:
        return sorted_values[0]
    pos = (len(sorted_values) - 1) * q
    low = int(pos)
    high = min(low + 1, len(sorted_values) - 1)
    return sorted_values[low] + (sorted_values[high] - sorted_values[low]) * (pos - low)


def percentile_of(sorted_samples, value):
    """Percentile of `value` within `sorted_samples`: the fraction of pro shots
    below it, counting ties as half (scipy's percentileofscore kind="mean").

    Clamped to [1, 99]: with a sample this small the empirical CDF cannot
    honestly resolve a 0th or 100th percentile, and those read as absolutes.
    """
    n = len(sorted_samples)
    if n < MIN_SHOTS_FOR_PERCENTILE:
        return None
    below = sum(1 for s in sorted_samples if s < value)
    equal = sum(1 for s in sorted_samples if s == value)
    pct = 100.0 * (below + 0.5 * equal) / n
    return max(1, min(99, int(round(pct))))


def implausible(key, value):
    """True when a value is outside what the *detector* could have measured
    correctly. These are not technique judgements — no bound here says a stride
    is too short to be good, only that a stride measured at 0.5% of stature is
    the pose tracker failing, and a 1-frame "trigger" is the segmenter latching
    onto noise. Both were observed on real clips during screening.

    Kept deliberately wide. A bound that starts excluding real batting is worse
    than useless: it would quietly reshape the reference distribution into
    whatever we expected to see.
    """
    if value is None:
        return False
    low, high = METRICS[key]["plausible"]
    return not (low <= value <= high)
