"""Shared numeric helpers, ported unchanged from analyze-batting.py /
analyze-bowling.py (provenance noted per function)."""

import numpy as np
import pandas as pd


# --- from analyze-batting.py -------------------------------------------------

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


def midpoint(point_a, point_b):
    if point_a is None or point_b is None:
        return None

    return (point_a + point_b) / 2.0


def point_distance(point_a, point_b):
    if point_a is None or point_b is None:
        return None

    return float(np.linalg.norm(point_a - point_b))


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


# --- from analyze-bowling.py -------------------------------------------------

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
