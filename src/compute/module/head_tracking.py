"""Monocular visual-gyro head tracking.

The tracker estimates camera rotation only.  It deliberately does not try to
estimate translation or absolute gravity: both are unobservable from a single
camera without additional assumptions or sensors.

The internal convention is ``R_key_from_head``: a bearing in the current head
frame is rotated into the keyframe.  The public quaternion is
``world <- head`` and is stored as ``(w, x, y, z)``.
"""

from dataclasses import dataclass
from enum import Enum
import math
from pathlib import Path

import cv2
import numpy as np

from .calibration import load_calibration


class TrackingState(str, Enum):
    """Quality of the most recent visual rotation estimate."""

    OK = "OK"
    DEGRADED = "DEGRADED"
    LOST = "LOST"


@dataclass(frozen=True)
class HeadPose:
    timestamp_s: float
    quaternion: tuple[float, float, float, float]
    roll_pitch_yaw_rad: tuple[float, float, float]
    heading_rad: float
    angular_velocity_rad_s: tuple[float, float, float]
    confidence: float
    state: TrackingState


@dataclass(frozen=True)
class HeadTrackerSettings:
    """Tuning values for the standalone experiment."""

    grid_rows: int = 4
    grid_cols: int = 6
    max_features_per_cell: int = 35
    feature_quality: float = 0.01
    feature_min_distance_px: float = 7.0
    lk_window_px: int = 21
    lk_pyramid_levels: int = 4
    lk_iterations: int = 25
    lk_epsilon: float = 0.03
    forward_backward_px: float = 2.5
    ransac_iterations: int = 220
    ransac_angle_deg: float = 1.75
    essential_threshold_px: float = 2.0
    essential_confidence: float = 0.999
    min_inliers: int = 18
    min_degraded_inliers: int = 8
    keyframe_min_active_features: int = 45
    # A fast turn can legitimately compress valid bearings into two image
    # buckets for a frame or two.  With the inlier/residual gates below, two
    # buckets is still enough to reject a single moving-object cluster while
    # avoiding false DEGRADED reports on rotational recordings.
    min_spread_buckets: int = 2
    spread_rows: int = 4
    spread_cols: int = 6
    keyframe_max_age_s: float = 8.0
    keyframe_min_overlap: float = 0.55
    lost_after_s: float = 1.25
    reference_window_s: float = 5.0


@dataclass
class _RotationEstimate:
    rotation_key_from_current: np.ndarray
    inlier_mask: np.ndarray
    residual_rad: float
    method: str


def _normalize_quaternion(quaternion):
    q = np.asarray(quaternion, dtype=np.float64)
    norm = np.linalg.norm(q)
    if not np.isfinite(norm) or norm < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    return q / norm


def _quaternion_multiply(left, right):
    w1, x1, y1, z1 = left
    w2, x2, y2, z2 = right
    return _normalize_quaternion(np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], dtype=np.float64))


def _quaternion_conjugate(quaternion):
    q = np.asarray(quaternion, dtype=np.float64)
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=np.float64)


def _quaternion_from_matrix(matrix):
    """Convert a proper 3x3 rotation matrix to a ``wxyz`` quaternion."""
    m = np.asarray(matrix, dtype=np.float64)
    trace = float(np.trace(m))
    if trace > 0.0:
        scale = math.sqrt(trace + 1.0) * 2.0
        q = np.array([
            0.25 * scale,
            (m[2, 1] - m[1, 2]) / scale,
            (m[0, 2] - m[2, 0]) / scale,
            (m[1, 0] - m[0, 1]) / scale,
        ])
    else:
        diagonal = np.diag(m)
        index = int(np.argmax(diagonal))
        if index == 0:
            scale = math.sqrt(max(1.0 + m[0, 0] - m[1, 1] - m[2, 2], 0.0)) * 2.0
            q = np.array([
                (m[2, 1] - m[1, 2]) / scale,
                0.25 * scale,
                (m[0, 1] + m[1, 0]) / scale,
                (m[0, 2] + m[2, 0]) / scale,
            ])
        elif index == 1:
            scale = math.sqrt(max(1.0 - m[0, 0] + m[1, 1] - m[2, 2], 0.0)) * 2.0
            q = np.array([
                (m[0, 2] - m[2, 0]) / scale,
                (m[0, 1] + m[1, 0]) / scale,
                0.25 * scale,
                (m[1, 2] + m[2, 1]) / scale,
            ])
        else:
            scale = math.sqrt(max(1.0 - m[0, 0] - m[1, 1] + m[2, 2], 0.0)) * 2.0
            q = np.array([
                (m[1, 0] - m[0, 1]) / scale,
                (m[0, 2] + m[2, 0]) / scale,
                (m[1, 2] + m[2, 1]) / scale,
                0.25 * scale,
            ])
    q = _normalize_quaternion(q)
    return q if q[0] >= 0.0 else -q


def _matrix_from_quaternion(quaternion):
    w, x, y, z = _normalize_quaternion(quaternion)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def _average_quaternions(quaternions):
    """Return the Markley/SO(3) average of an iterable of quaternions."""
    values = [_normalize_quaternion(value) for value in quaternions]
    if not values:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    reference = values[0]
    accumulator = np.zeros((4, 4), dtype=np.float64)
    for value in values:
        if np.dot(value, reference) < 0.0:
            value = -value
        accumulator += np.outer(value, value)
    eigenvalues, eigenvectors = np.linalg.eigh(accumulator)
    result = eigenvectors[:, int(np.argmax(eigenvalues))]
    result = _normalize_quaternion(result)
    return result if np.dot(result, reference) >= 0.0 else -result


def _rotation_vector_to_matrix(rotation_vector):
    matrix, _ = cv2.Rodrigues(np.asarray(rotation_vector, dtype=np.float64).reshape(3, 1))
    return matrix


def _rotation_matrix_to_vector(matrix):
    vector, _ = cv2.Rodrigues(np.asarray(matrix, dtype=np.float64))
    return vector.reshape(3)


def _best_fit_rotation(target, source):
    """Find R such that ``target ~= R @ source`` for bearing rows."""
    target = np.asarray(target, dtype=np.float64)
    source = np.asarray(source, dtype=np.float64)
    cross_covariance = target.T @ source
    left, _, right_transpose = np.linalg.svd(cross_covariance)
    correction = np.eye(3)
    correction[2, 2] = np.linalg.det(left @ right_transpose)
    return left @ correction @ right_transpose


def _wrap_angle(angle):
    return (float(angle) + math.pi) % (2.0 * math.pi) - math.pi


class HeadTracker:
    """Estimate rotation from a stream of left-camera images.

    ``config`` is normally the dictionary returned by ``load_config``.  For
    focused experiments it may also contain ``head_tracking.camera_matrix``
    and ``head_tracking.distortion`` directly, avoiding a calibration file.
    """

    def __init__(self, config):
        self.config = config or {}
        self.settings = self._make_settings(self.config.get("head_tracking", {}))
        self.camera_matrix, self.distortion = self._load_intrinsics(self.config)
        self._rng = np.random.default_rng(0)

        self._previous_gray = None
        self._previous_points = np.empty((0, 2), dtype=np.float32)
        self._keyframe_gray = None
        self._keyframe_points = np.empty((0, 2), dtype=np.float32)
        self._keyframe_bearings = np.empty((0, 3), dtype=np.float64)
        self._keyframe_timestamp_s = None
        self._keyframe_raw_quaternion = np.array([1.0, 0.0, 0.0, 0.0])
        self._last_keyframe_rotation = np.eye(3, dtype=np.float64)
        self._previous_timestamp_s = None
        self._last_rotation_timestamp_s = None

        self._raw_quaternion = np.array([1.0, 0.0, 0.0, 0.0])
        # Quaternion that changes the raw visual world into the current
        # display world.  It starts as identity and is updated once the
        # reacquisition reference window has been averaged.
        self._reference_transform = np.array([1.0, 0.0, 0.0, 0.0])
        self._reference_samples = []
        self._reference_started_s = None
        self._reference_ready = False
        self._last_timestamp_s = None
        self._last_good_timestamp_s = None
        self._last_angular_velocity = np.zeros(3, dtype=np.float64)
        self._lost_since_s = None
        self._tracking_ever_succeeded = False
        self.last_method = "uninitialized"
        self.last_inliers = 0
        self.last_spread = 0
        self.last_residual_rad = float("inf")

    @staticmethod
    def _make_settings(overrides):
        values = {field.name: getattr(HeadTrackerSettings(), field.name)
                  for field in HeadTrackerSettings.__dataclass_fields__.values()}
        for name in values:
            if name in overrides:
                values[name] = overrides[name]
        return HeadTrackerSettings(**values)

    @staticmethod
    def _load_intrinsics(config):
        settings = config.get("head_tracking", {})
        camera_matrix = settings.get("camera_matrix", config.get("camera_matrix"))
        distortion = settings.get("distortion", config.get("distortion"))
        calibration = config.get("calibration")
        calibration_data = None
        if camera_matrix is None:
            if calibration is None:
                raise ValueError("HeadTracker needs calibration or head_tracking.camera_matrix")
            if isinstance(calibration, (str, Path)):
                calibration_data = load_calibration(calibration)
            else:
                calibration_data = calibration
            camera_matrix = calibration_data.get("K1")
            distortion = calibration_data.get("D1") if distortion is None else distortion
            if camera_matrix is None:
                raise ValueError("Calibration is missing K1 for the left camera")
        matrix = np.asarray(camera_matrix, dtype=np.float64).reshape(3, 3)
        if distortion is None:
            distortion = np.zeros(5, dtype=np.float64)
        distortion = np.asarray(distortion, dtype=np.float64).reshape(-1, 1)
        return matrix, distortion

    @property
    def reference_ready(self):
        return self._reference_ready

    @property
    def has_tracking(self):
        return self._last_good_timestamp_s is not None and self._lost_since_s is None

    def _gray(self, image):
        if image is None or not isinstance(image, np.ndarray) or image.size == 0:
            raise ValueError("HeadTracker received an empty image")
        if image.ndim == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        elif image.ndim == 2:
            gray = image
        else:
            raise ValueError("HeadTracker expects a grayscale or BGR image")
        if gray.dtype != np.uint8:
            gray = cv2.convertScaleAbs(gray)
        return np.ascontiguousarray(gray)

    def _scaled_camera_matrix(self, width, height):
        matrix = self.camera_matrix.copy()
        calibration = self.config.get("calibration")
        if not isinstance(calibration, (str, Path)):
            return matrix
        try:
            with np.load(calibration, allow_pickle=False) as data:
                image_size = tuple(int(value) for value in data["image_size"].ravel())
        except (KeyError, OSError, ValueError):
            return matrix
        calibration_width, calibration_height = image_size
        if calibration_width <= 0 or calibration_height <= 0:
            return matrix
        scale_x = width / calibration_width
        scale_y = height / calibration_height
        matrix[0, :] *= scale_x
        matrix[1, :] *= scale_y
        return matrix

    def _bearing_vectors(self, points, image_shape):
        height, width = image_shape[:2]
        matrix = self._scaled_camera_matrix(width, height)
        normalized = cv2.undistortPoints(
            np.asarray(points, dtype=np.float32).reshape(-1, 1, 2),
            matrix, self.distortion).reshape(-1, 2)
        bearings = np.column_stack((normalized, np.ones(len(normalized))))
        norms = np.linalg.norm(bearings, axis=1, keepdims=True)
        return bearings / np.maximum(norms, 1e-12)

    def _detect_features(self, gray):
        settings = self.settings
        height, width = gray.shape
        features = []
        for row in range(settings.grid_rows):
            y0, y1 = row * height // settings.grid_rows, (row + 1) * height // settings.grid_rows
            for col in range(settings.grid_cols):
                x0, x1 = col * width // settings.grid_cols, (col + 1) * width // settings.grid_cols
                found = cv2.goodFeaturesToTrack(
                    gray[y0:y1, x0:x1],
                    maxCorners=settings.max_features_per_cell,
                    qualityLevel=settings.feature_quality,
                    minDistance=settings.feature_min_distance_px,
                    blockSize=7,
                    useHarrisDetector=False,
                )
                if found is not None:
                    points = found.reshape(-1, 2).astype(np.float32)
                    points += np.array([x0, y0], dtype=np.float32)
                    features.append(points)
        if not features:
            return np.empty((0, 2), dtype=np.float32)
        return np.concatenate(features, axis=0)

    def _predicted_points(self, points, image_shape, dt):
        if not len(points) or not np.any(self._last_angular_velocity):
            return None
        # omega is expressed in the current head frame.  A stationary world
        # point therefore moves from previous camera coordinates by -omega*dt.
        rotation = _rotation_vector_to_matrix(-self._last_angular_velocity * dt)
        bearings = self._bearing_vectors(points, image_shape)
        projected, _ = cv2.projectPoints(
            bearings.reshape(-1, 1, 3),
            _rotation_matrix_to_vector(rotation),
            np.zeros(3),
            self._scaled_camera_matrix(image_shape[1], image_shape[0]),
            self.distortion,
        )
        return projected.reshape(-1, 2).astype(np.float32)

    def _track_points(self, previous_gray, current_gray, points, image_shape, dt):
        if len(points) == 0:
            return np.empty((0,), dtype=bool), np.empty((0, 2), dtype=np.float32)
        settings = self.settings
        prediction = self._predicted_points(points, image_shape, dt)
        flags = cv2.OPTFLOW_USE_INITIAL_FLOW if prediction is not None else 0
        target, status, _ = cv2.calcOpticalFlowPyrLK(
            previous_gray,
            current_gray,
            points.reshape(-1, 1, 2),
            None if prediction is None else prediction.reshape(-1, 1, 2),
            winSize=(settings.lk_window_px, settings.lk_window_px),
            maxLevel=settings.lk_pyramid_levels,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
                      settings.lk_iterations, settings.lk_epsilon),
            flags=flags,
        )
        if target is None or status is None:
            return np.zeros(len(points), dtype=bool), np.zeros_like(points)
        target = target.reshape(-1, 2)
        valid = status.reshape(-1).astype(bool) & np.isfinite(target).all(axis=1)
        height, width = image_shape[:2]
        valid &= (target[:, 0] >= 0) & (target[:, 0] < width)
        valid &= (target[:, 1] >= 0) & (target[:, 1] < height)

        if np.count_nonzero(valid) >= 4:
            backward, back_status, _ = cv2.calcOpticalFlowPyrLK(
                current_gray, previous_gray, target.reshape(-1, 1, 2), None,
                winSize=(settings.lk_window_px, settings.lk_window_px),
                maxLevel=settings.lk_pyramid_levels,
                criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
                          settings.lk_iterations, settings.lk_epsilon),
            )
            if backward is not None:
                error = np.linalg.norm(backward.reshape(-1, 2) - points, axis=1)
                valid &= back_status.reshape(-1).astype(bool)
                valid &= np.isfinite(error) & (error <= settings.forward_backward_px)
        return valid, target

    def _rotation_ransac(self, keyframe_bearings, current_bearings):
        settings = self.settings
        count = len(keyframe_bearings)
        if count < 3:
            return None
        threshold = math.radians(settings.ransac_angle_deg)
        best = None
        for _ in range(settings.ransac_iterations):
            sample = self._rng.choice(count, 3, replace=False)
            if np.linalg.matrix_rank(keyframe_bearings[sample]) < 2:
                continue
            rotation = _best_fit_rotation(keyframe_bearings[sample], current_bearings[sample])
            residuals = np.arccos(np.clip(
                np.sum(keyframe_bearings * (rotation @ current_bearings.T).T, axis=1), -1.0, 1.0))
            inliers = residuals <= threshold
            inlier_count = int(np.count_nonzero(inliers))
            if inlier_count == 0:
                continue
            median = float(np.median(residuals[inliers]))
            score = (inlier_count, -median)
            if best is None or score > best[0]:
                best = score, inliers
        if best is None:
            return None
        inliers = best[1]
        rotation = _best_fit_rotation(keyframe_bearings[inliers], current_bearings[inliers])
        for _ in range(2):
            residuals = np.arccos(np.clip(
                np.sum(keyframe_bearings * (rotation @ current_bearings.T).T, axis=1), -1.0, 1.0))
            inliers = residuals <= threshold
            if np.count_nonzero(inliers) < 3:
                break
            rotation = _best_fit_rotation(keyframe_bearings[inliers], current_bearings[inliers])
        residuals = np.arccos(np.clip(
            np.sum(keyframe_bearings * (rotation @ current_bearings.T).T, axis=1), -1.0, 1.0))
        inliers = residuals <= threshold
        if not np.any(inliers):
            return None
        return _RotationEstimate(rotation, inliers, float(np.median(residuals[inliers])), "rotation-ransac")

    def _essential_fallback(self, keyframe_points, current_points, image_shape):
        if len(keyframe_points) < 5:
            return None
        matrix = self._scaled_camera_matrix(image_shape[1], image_shape[0])
        first = cv2.undistortPoints(
            keyframe_points.reshape(-1, 1, 2), matrix, self.distortion).reshape(-1, 2)
        second = cv2.undistortPoints(
            current_points.reshape(-1, 1, 2), matrix, self.distortion).reshape(-1, 2)
        focal = max(float(matrix[0, 0]), float(matrix[1, 1]), 1.0)
        threshold = self.settings.essential_threshold_px / focal
        try:
            essential, mask = cv2.findEssentialMat(
                first, second, np.eye(3), method=cv2.RANSAC,
                prob=self.settings.essential_confidence, threshold=threshold)
            if essential is None:
                return None
            essential = np.asarray(essential, dtype=np.float64)
            if essential.shape[0] > 3:
                essential = essential[:3]
            _, rotation_current_from_key, _, pose_mask = cv2.recoverPose(
                essential, first, second, np.eye(3), mask=mask)
        except cv2.error:
            return None
        inliers = np.asarray(pose_mask).reshape(-1).astype(bool)
        if np.count_nonzero(inliers) < self.settings.min_degraded_inliers:
            return None
        rotation_key_from_current = np.asarray(rotation_current_from_key, dtype=np.float64).T
        key_bearings = self._bearing_vectors(keyframe_points, image_shape)
        current_bearings = self._bearing_vectors(current_points, image_shape)
        residuals = np.arccos(np.clip(
            np.sum(key_bearings * (rotation_key_from_current @ current_bearings.T).T, axis=1),
            -1.0, 1.0))
        inliers &= residuals <= max(math.radians(self.settings.ransac_angle_deg) * 2.5, 0.05)
        if np.count_nonzero(inliers) < self.settings.min_degraded_inliers:
            return None
        return _RotationEstimate(rotation_key_from_current, inliers,
                                 float(np.median(residuals[inliers])), "essential-recovery")

    def _estimate_rotation(self, keyframe_points, current_points, keyframe_bearings,
                           current_bearings, image_shape):
        estimate = self._rotation_ransac(keyframe_bearings, current_bearings)
        if estimate is not None:
            inliers = int(np.count_nonzero(estimate.inlier_mask))
            if inliers >= self.settings.min_inliers:
                return estimate
        fallback = self._essential_fallback(keyframe_points, current_points, image_shape)
        if fallback is not None:
            return fallback
        return estimate

    def _spread(self, points, image_shape):
        if len(points) == 0:
            return 0
        rows, cols = self.settings.spread_rows, self.settings.spread_cols
        height, width = image_shape[:2]
        bucket_x = np.clip((points[:, 0] * cols / width).astype(int), 0, cols - 1)
        bucket_y = np.clip((points[:, 1] * rows / height).astype(int), 0, rows - 1)
        return int(len(np.unique(bucket_y * cols + bucket_x)))

    def _confidence_and_state(self, estimate, points, image_shape):
        if estimate is None:
            return 0.0, TrackingState.LOST, 0
        inliers = int(np.count_nonzero(estimate.inlier_mask))
        spread = self._spread(points[estimate.inlier_mask], image_shape)
        total = max(len(points), 1)
        inlier_score = min(1.0, inliers / max(self.settings.min_inliers * 2.0, 1.0))
        fraction_score = min(1.0, inliers / total / 0.75)
        spread_score = min(1.0, spread / max(self.settings.grid_rows * self.settings.grid_cols * 0.5, 1.0))
        residual_score = math.exp(-estimate.residual_rad / max(math.radians(self.settings.ransac_angle_deg), 1e-6))
        confidence = float(np.clip(
            0.35 * inlier_score + 0.25 * fraction_score +
            0.25 * spread_score + 0.15 * residual_score, 0.0, 1.0))
        if (inliers >= self.settings.min_inliers and
                spread >= self.settings.min_spread_buckets and confidence >= 0.55):
            state = TrackingState.OK
        elif inliers >= self.settings.min_degraded_inliers and confidence >= 0.20:
            state = TrackingState.DEGRADED
        else:
            state = TrackingState.LOST
        return confidence, state, spread

    def _raw_pose(self, timestamp_s, angular_velocity, confidence, state):
        output_quaternion = _quaternion_multiply(self._reference_transform, self._raw_quaternion)
        rotation = _matrix_from_quaternion(output_quaternion)
        forward = rotation @ np.array([0.0, 0.0, 1.0])
        heading = _wrap_angle(math.atan2(float(forward[0]), float(forward[2])))
        horizontal = max(math.hypot(float(forward[0]), float(forward[2])), 1e-12)
        pitch = math.atan2(float(-forward[1]), horizontal)
        yaw_rotation = _rotation_vector_to_matrix(np.array([0.0, heading, 0.0]))
        pitch_rotation = _rotation_vector_to_matrix(np.array([pitch, 0.0, 0.0]))
        residual = yaw_rotation.T @ pitch_rotation.T @ rotation
        roll = math.atan2(float(residual[1, 0]), float(residual[0, 0]))
        return HeadPose(
            timestamp_s=float(timestamp_s),
            quaternion=tuple(float(value) for value in output_quaternion),
            roll_pitch_yaw_rad=(float(roll), float(pitch), float(heading)),
            heading_rad=float(heading),
            angular_velocity_rad_s=tuple(float(value) for value in angular_velocity),
            confidence=float(confidence),
            state=state,
        )

    def _start_keyframe(self, gray, points, timestamp_s, raw_quaternion=None):
        points = np.asarray(points, dtype=np.float32).reshape(-1, 2)
        self._keyframe_gray = gray.copy()
        self._keyframe_points = points.copy()
        self._keyframe_bearings = self._bearing_vectors(points, gray.shape)
        self._keyframe_timestamp_s = float(timestamp_s)
        if raw_quaternion is not None:
            self._keyframe_raw_quaternion = _normalize_quaternion(raw_quaternion)
        self._previous_gray = gray
        self._previous_points = points.copy()
        self._previous_timestamp_s = float(timestamp_s)
        self._last_keyframe_rotation = np.eye(3, dtype=np.float64)
        self._last_rotation_timestamp_s = float(timestamp_s)

    def _try_reacquire(self, gray, timestamp_s):
        points = self._detect_features(gray)
        if len(points) < self.settings.min_degraded_inliers:
            return False
        self._start_keyframe(gray, points, timestamp_s, self._raw_quaternion)
        # A new keyframe is only a candidate reacquisition.  The reference
        # window is restarted, but tracking remains LOST until a relative
        # rotation has actually been measured.
        self._reference_started_s = None
        self._reference_samples = []
        self._reference_ready = False
        self._lost_since_s = float(timestamp_s)
        return True

    def _update_reference(self, timestamp_s):
        if self._reference_started_s is None:
            self._reference_started_s = float(timestamp_s)
        if self._reference_ready:
            return
        self._reference_samples.append(self._raw_quaternion.copy())
        if timestamp_s - self._reference_started_s < self.settings.reference_window_s:
            return
        average = _average_quaternions(self._reference_samples)
        average_matrix = _matrix_from_quaternion(average)
        forward = average_matrix @ np.array([0.0, 0.0, 1.0])
        heading = math.atan2(float(forward[0]), float(forward[2]))
        pitch = math.atan2(float(-forward[1]), max(math.hypot(float(forward[0]), float(forward[2])), 1e-12))
        yaw = _rotation_vector_to_matrix(np.array([0.0, heading, 0.0]))
        tilt = _rotation_vector_to_matrix(np.array([pitch, 0.0, 0.0]))
        # Remove only the average tilt.  The average yaw is intentionally not
        # removed, so a tracking reacquisition does not reset heading.
        average_tilt = yaw @ tilt @ yaw.T
        self._reference_transform = _quaternion_conjugate(_quaternion_from_matrix(average_tilt))
        self._reference_ready = True

    def update(self, left, timestamp_s):
        """Process one left image and return a frozen :class:`HeadPose`."""
        timestamp_s = float(timestamp_s)
        if not math.isfinite(timestamp_s):
            raise ValueError("HeadTracker timestamp must be finite")
        gray = self._gray(left)
        if self._previous_timestamp_s is None:
            dt = 1.0 / 30.0
        else:
            dt = timestamp_s - self._previous_timestamp_s
            if not math.isfinite(dt) or dt <= 0.0:
                dt = 1.0 / 30.0
        self._last_timestamp_s = timestamp_s

        if self._keyframe_gray is None:
            points = self._detect_features(gray)
            if len(points) >= self.settings.min_degraded_inliers:
                self._start_keyframe(gray, points, timestamp_s, self._raw_quaternion)
            self._lost_since_s = timestamp_s
            return self._raw_pose(timestamp_s, np.zeros(3), 0.0, TrackingState.LOST)

        valid, current_points = self._track_points(
            self._previous_gray, gray, self._previous_points, gray.shape, dt)
        if np.count_nonzero(valid) < self.settings.min_degraded_inliers:
            if self._lost_since_s is None:
                self._lost_since_s = timestamp_s
            self._last_angular_velocity[:] = 0.0
            self.last_method = "lost"
            self.last_inliers = 0
            self.last_spread = 0
            self.last_residual_rad = float("inf")
            if (timestamp_s - self._lost_since_s >= self.settings.lost_after_s or
                    len(self._previous_points) < self.settings.min_degraded_inliers):
                self._try_reacquire(gray, timestamp_s)
            else:
                # Keep the last geometrically consistent image/point pair so
                # the next frame still has a chance to recover with LK.
                pass
            return self._raw_pose(timestamp_s, np.zeros(3), 0.0, TrackingState.LOST)

        keyframe_point_count = len(self._keyframe_points)
        tracked_keyframe_points = self._keyframe_points[valid]
        tracked_keyframe_bearings = self._keyframe_bearings[valid]
        tracked_current_points = current_points[valid]
        tracked_current_bearings = self._bearing_vectors(tracked_current_points, gray.shape)
        estimate = self._estimate_rotation(
            tracked_keyframe_points, tracked_current_points,
            tracked_keyframe_bearings, tracked_current_bearings, gray.shape)
        confidence, state, spread = self._confidence_and_state(
            estimate, tracked_current_points, gray.shape)

        # Keep the keyframe correspondence arrays aligned with the previous
        # image points after LK rejects tracks.  Without this, the next mask
        # would index unrelated keyframe bearings.
        self._keyframe_points = tracked_keyframe_points.copy()
        self._keyframe_bearings = tracked_keyframe_bearings.copy()
        self._previous_gray = gray
        self._previous_points = current_points[valid].copy()
        self._previous_timestamp_s = timestamp_s
        if estimate is None or state == TrackingState.LOST:
            if self._lost_since_s is None:
                self._lost_since_s = timestamp_s
            self.last_method = "lost"
            self.last_inliers = 0 if estimate is None else int(np.count_nonzero(estimate.inlier_mask))
            self.last_spread = spread
            self.last_residual_rad = float("inf") if estimate is None else estimate.residual_rad
            self._last_angular_velocity[:] = 0.0
            return self._raw_pose(timestamp_s, np.zeros(3), confidence, TrackingState.LOST)

        was_lost = self._lost_since_s is not None
        if was_lost:
            self._reference_started_s = None
            self._reference_samples = []
            self._reference_ready = False
        rotation_key_from_current = estimate.rotation_key_from_current
        previous_rotation_key_from_current = self._last_keyframe_rotation
        relative_previous_from_current = previous_rotation_key_from_current.T @ rotation_key_from_current
        rotation_dt = timestamp_s - self._last_rotation_timestamp_s
        if not math.isfinite(rotation_dt) or rotation_dt <= 0.0:
            rotation_dt = dt
        angular_velocity = _rotation_matrix_to_vector(relative_previous_from_current) / max(rotation_dt, 1e-6)
        self._last_angular_velocity = angular_velocity
        self._raw_quaternion = _quaternion_multiply(
            self._keyframe_raw_quaternion,
            _quaternion_from_matrix(rotation_key_from_current),
        )
        self._last_keyframe_rotation = rotation_key_from_current
        self._last_rotation_timestamp_s = timestamp_s
        self._last_good_timestamp_s = timestamp_s
        self._lost_since_s = None
        self._tracking_ever_succeeded = True
        self._update_reference(timestamp_s)
        self.last_method = estimate.method
        self.last_inliers = int(np.count_nonzero(estimate.inlier_mask))
        self.last_spread = spread
        self.last_residual_rad = estimate.residual_rad

        tracked_fraction = len(tracked_current_points) / max(keyframe_point_count, 1)
        if (len(tracked_current_points) < self.settings.keyframe_min_active_features or
                tracked_fraction < self.settings.keyframe_min_overlap or
                timestamp_s - self._keyframe_timestamp_s >= self.settings.keyframe_max_age_s):
            refreshed_points = self._detect_features(gray)
            if len(refreshed_points) < self.settings.min_degraded_inliers:
                refreshed_points = self._previous_points
            self._start_keyframe(gray, refreshed_points, timestamp_s, self._raw_quaternion)

        return self._raw_pose(timestamp_s, angular_velocity, confidence, state)


__all__ = ["HeadPose", "HeadTracker", "HeadTrackerSettings", "TrackingState"]
