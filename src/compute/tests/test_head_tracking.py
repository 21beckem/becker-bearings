"""Focused checks for the standalone visual-gyro tracker."""

from pathlib import Path
import sys
import unittest

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from module.head_tracking import HeadTracker, TrackingState, _rotation_vector_to_matrix


class HeadTrackingTests(unittest.TestCase):
    def setUp(self):
        self.camera_matrix = np.array(
            [[450.0, 0.0, 320.0], [0.0, 450.0, 240.0], [0.0, 0.0, 1.0]])
        self.config = {
            "head_tracking": {
                "camera_matrix": self.camera_matrix.tolist(),
                "distortion": [0.0] * 5,
                "min_inliers": 10,
                "min_degraded_inliers": 5,
                "min_spread_buckets": 2,
                "ransac_iterations": 80,
            }
        }

    def test_rotation_ransac_rejects_outliers(self):
        tracker = HeadTracker(self.config)
        rng = np.random.default_rng(7)
        current = rng.normal(size=(80, 3))
        current[:, 2] = np.abs(current[:, 2]) + 1.0
        current /= np.linalg.norm(current, axis=1, keepdims=True)
        expected = _rotation_vector_to_matrix([0.08, -0.04, 0.12])
        keyframe = (expected @ current.T).T
        keyframe[:15] = rng.normal(size=(15, 3))
        keyframe[:15] /= np.linalg.norm(keyframe[:15], axis=1, keepdims=True)

        estimate = tracker._rotation_ransac(keyframe, current)

        self.assertIsNotNone(estimate)
        self.assertGreaterEqual(int(estimate.inlier_mask.sum()), 60)
        self.assertLess(np.linalg.norm(estimate.rotation_key_from_current - expected), 0.02)

    def test_update_returns_lost_until_a_rotation_is_observed(self):
        tracker = HeadTracker(self.config)
        image = np.zeros((480, 640), np.uint8)
        rng = np.random.default_rng(2)
        points = np.column_stack((rng.integers(25, 615, 180), rng.integers(25, 455, 180)))
        for point in points:
            cv2.circle(image, tuple(point), 2, 255, -1)
        first = tracker.update(image, 0.0)
        self.assertEqual(first.state, TrackingState.LOST)

        rotation = _rotation_vector_to_matrix([0.02, -0.03, 0.05])
        homography = self.camera_matrix @ rotation.T @ np.linalg.inv(self.camera_matrix)
        homography /= homography[2, 2]
        moved = cv2.warpPerspective(image, homography, (640, 480))
        second = tracker.update(moved, 1.0 / 30.0)

        self.assertIn(second.state, (TrackingState.OK, TrackingState.DEGRADED))
        self.assertGreater(second.confidence, 0.2)
        self.assertTrue(np.isfinite(second.angular_velocity_rad_s).all())

    def test_repeated_timestamp_is_handled_without_nan(self):
        tracker = HeadTracker(self.config)
        image = np.zeros((480, 640), np.uint8)
        first = tracker.update(image, 1.0)
        second = tracker.update(image, 1.0)
        self.assertEqual(first.state, TrackingState.LOST)
        self.assertTrue(np.isfinite(second.quaternion).all())


if __name__ == "__main__":
    unittest.main()
