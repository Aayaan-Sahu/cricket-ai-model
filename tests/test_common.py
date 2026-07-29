import numpy as np

from cricket_analysis.common import (
    cv,
    finite_float,
    joint_angle_deg,
    safe_ratio,
    score_label,
)


def test_finite_float():
    assert finite_float(None) is None
    assert finite_float(float("nan")) is None
    assert finite_float(float("inf")) is None
    assert finite_float(3) == 3.0
    assert finite_float(np.float64(2.5)) == 2.5


def test_safe_ratio():
    assert safe_ratio(10, 2) == 5.0
    assert safe_ratio(10, 0) is None
    assert safe_ratio(10, -1) is None
    assert safe_ratio(None, 2) is None


def test_cv():
    assert cv([]) is None
    assert cv([None, float("nan")]) is None
    assert cv([5.0, 5.0, 5.0]) == 0.0
    # mean 10, population std 2 -> cv 0.2
    assert abs(cv([8.0, 10.0, 12.0]) - np.std([8, 10, 12]) / 10.0) < 1e-12
    # zero-mean values have no meaningful cv
    assert cv([-1.0, 1.0]) is None


def test_score_label_lower_is_better():
    assert score_label(0.05, 0.15, 0.30) == "good"
    assert score_label(0.20, 0.15, 0.30) == "ok"
    assert score_label(0.40, 0.15, 0.30) == "needs work"
    assert score_label(None, 0.15, 0.30) == "unknown"


def test_score_label_higher_is_better():
    assert score_label(0.9, 0.8, 0.5, lower_is_better=False) == "good"
    assert score_label(0.6, 0.8, 0.5, lower_is_better=False) == "ok"
    assert score_label(0.2, 0.8, 0.5, lower_is_better=False) == "needs work"


def test_joint_angle_deg():
    # Right angle at the knee.
    assert abs(joint_angle_deg([0, 0], [0, 1], [1, 1]) - 90.0) < 1e-9
    # Straight leg.
    assert abs(joint_angle_deg([0, 0], [0, 1], [0, 2]) - 180.0) < 1e-9
    # Degenerate input.
    assert joint_angle_deg([0, 0], [0, 0], [1, 1]) is None
    assert joint_angle_deg(None, [0, 0], [1, 1]) is None
