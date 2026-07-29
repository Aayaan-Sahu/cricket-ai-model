"""Point tracking and smoothing, ported verbatim from the root utils.py.

Copied rather than imported so the package is self-contained when installed
outside the repo (the worker Docker image installs only this package plus the
weights). Keep in sync with utils.py until the legacy scripts are deleted.
"""

import cv2
import numpy as np
import pandas as pd


def get_visible_keypoint(kpts, idx, conf_threshold):
    x, y, conf = kpts[idx]

    if conf <= conf_threshold:
        return None, float(conf)

    return np.array([x, y], dtype=np.float32), float(conf)


def smooth_signal(series, window=7, fill_value=None):
    values = pd.to_numeric(series, errors="coerce")
    values = values.interpolate(limit=5, limit_direction="both")

    if fill_value is None:
        median = values.median()
        fill_value = 0.0 if pd.isna(median) else median

    values = values.fillna(fill_value)
    values = values.rolling(window=window, center=True, min_periods=1).median()
    return values.rolling(window=window, center=True, min_periods=1).mean()


class PointKalmanTracker:
    """
    Simple constant-velocity Kalman tracker for a 2D point.

    State:
        [x, y, vx, vy]

    Measurement:
        [x, y]
    """

    def __init__(self, fps, process_noise=35.0, measurement_noise=80.0, frame_size=None):
        self.dt = 1.0 / fps
        self.frame_size = frame_size
        self.kf = cv2.KalmanFilter(4, 2)

        # State transition matrix.
        # x' = x + vx * dt
        # y' = y + vy * dt
        self.kf.transitionMatrix = np.array([
            [1, 0, self.dt, 0],
            [0, 1, 0, self.dt],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
        ], dtype=np.float32)

        # Measurement matrix: we observe x and y only.
        self.kf.measurementMatrix = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0],
        ], dtype=np.float32)

        # Process noise: higher = allows faster acceleration/change.
        self.kf.processNoiseCov = np.eye(4, dtype=np.float32) * process_noise

        # Measurement noise: higher = trust YOLO measurements less.
        self.base_measurement_noise = measurement_noise
        self.kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * measurement_noise

        # Initial uncertainty.
        self.kf.errorCovPost = np.eye(4, dtype=np.float32) * 500.0

        self.initialized = False
        self.missed_frames = 0

    def initialize(self, x, y):
        self.kf.statePre = np.array([[x], [y], [0], [0]], dtype=np.float32)
        self.kf.statePost = np.array([[x], [y], [0], [0]], dtype=np.float32)
        self.initialized = True
        self.missed_frames = 0

    def update(self, measurement_xy=None, measurement_conf=0.0):
        """
        measurement_xy:
            np.array([x, y]) or None

        measurement_conf:
            0.0 to 1.0. Higher means trust the detection more.
        """

        if not self.initialized:
            if measurement_xy is None:
                return None, "not_initialized"

            self.initialize(float(measurement_xy[0]), float(measurement_xy[1]))
            return measurement_xy.astype(float), "initialized"

        # Always predict first.
        prediction = self.kf.predict()
        pred_xy = np.array([
            float(prediction[0, 0]),
            float(prediction[1, 0])
        ])

        if measurement_xy is None:
            self.missed_frames += 1
            return pred_xy, "kalman_predict_only"

        measurement_xy = np.array(measurement_xy, dtype=np.float32)

        # Reject obvious jumps. This helps when YOLO briefly locks onto
        # another person/object or a bad helmet/head estimate.
        dist = np.linalg.norm(measurement_xy - pred_xy)
        max_reasonable_jump = None
        if self.frame_size is not None:
            max_reasonable_jump = 0.18 * max(self.frame_size)

        if max_reasonable_jump is not None and dist > max_reasonable_jump and self.missed_frames < 8:
            self.missed_frames += 1
            return pred_xy, "kalman_rejected_jump"

        # Adaptive measurement noise:
        # - high-confidence head keypoints: trust measurement more
        # - bbox fallback: trust measurement less
        measurement_conf = float(np.clip(measurement_conf, 0.05, 1.0))
        adaptive_noise = self.base_measurement_noise / measurement_conf
        self.kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * adaptive_noise

        corrected = self.kf.correct(np.array([
            [measurement_xy[0]],
            [measurement_xy[1]]
        ], dtype=np.float32))

        self.missed_frames = 0

        corrected_xy = np.array([
            float(corrected[0, 0]),
            float(corrected[1, 0])
        ])

        return corrected_xy, "kalman_corrected"
