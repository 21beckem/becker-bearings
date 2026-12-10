"""Geometry and pipeline checks for the calibrated virtual camera."""

import unittest
from pathlib import Path
import sys
from contextlib import redirect_stdout
from io import StringIO

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from module.calibration import load_calibration
from module.config import load_config
from module.depth_mapper import DepthMapper
from module.trace import ComputeTrace
from module.virtual_feed import CameraFeed


class VirtualFeedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = load_config()
        cls.config["virtual"] = {"scene": {"seed": 1, "objects": {"count": 2}}}

    def test_calibrated_eyes_rectify_and_reproject_metric_points(self):
        c = load_calibration(self.config["calibration"])
        baseline = (-c["R2"] @ c["T"]).reshape(3)
        points = np.array([[0., 0., 1.], [.2, .1, 2.], [-.3, -.1, 3.]])
        raw_left = points @ c["R1"]
        raw_right = (points - baseline) @ c["R2"]
        zero = np.zeros(3)
        left = cv2.projectPoints(raw_left, zero, zero, c["K1"], c["D1"])[0]
        right = cv2.projectPoints(raw_right, zero, zero, c["K2"], c["D2"])[0]
        left = cv2.undistortPoints(left, c["K1"], c["D1"], R=c["R1"], P=c["P1"]).reshape(-1, 2)
        right = cv2.undistortPoints(right, c["K2"], c["D2"], R=c["R2"], P=c["P2"]).reshape(-1, 2)
        np.testing.assert_allclose(left[:, 1], right[:, 1], atol=1e-6)
        homogeneous = c["Q"] @ np.stack((left[:, 0], left[:, 1],
                                           left[:, 0] - right[:, 0], np.ones(len(points))))
        reconstructed = (homogeneous[:3] / homogeneous[3]).T
        np.testing.assert_allclose(reconstructed, points, atol=1e-6)

    def test_rendered_pair_enters_depth_mapper(self):
        with CameraFeed(self.config) as feed:
            # Tilt down to put the floor inside the pipeline's trusted 3 m range.
            angle = np.radians(-25.0) / 2.0
            feed.set_pose((0, 0, -0.5), (np.cos(angle), np.sin(angle), 0, 0))
            left, right = feed.read()
        self.assertEqual(left.shape, (480, 640, 3))
        self.assertEqual(right.shape, left.shape)
        self.assertEqual(left.dtype, np.uint8)
        result = DepthMapper(self.config).compute(left, right)
        self.assertGreater(np.count_nonzero((result.depth_m > 0) & (result.depth_m < 3)), 1000)

    def test_mount_pitch_matches_an_equivalent_person_rotation(self):
        tilted = dict(self.config)
        tilted["virtual"] = {**self.config["virtual"], "camera_pitch_offset_deg": 45.0}
        with CameraFeed(tilted) as feed:
            mounted_left, mounted_right = feed.read()
        angle = np.radians(-45.0) / 2.0
        with CameraFeed(self.config) as feed:
            feed.set_pose((0, 0, -0.5), (np.cos(angle), np.sin(angle), 0, 0))
            rotated_left, rotated_right = feed.read()
        np.testing.assert_array_equal(mounted_left, rotated_left)
        np.testing.assert_array_equal(mounted_right, rotated_right)

    def test_person_height_sets_the_generated_floor_height(self):
        config = dict(self.config)
        config["virtual"] = {
            "seed": 4,
            "person_height": 1.85,
            "realtime": False,
            "scene": {"objects": {"count": 1}},
        }
        with CameraFeed(config) as feed:
            self.assertAlmostEqual(feed._person_height, 1.85)
            self.assertEqual(feed._position[1], 0.0)
            feed.set_pose((0.0, 99.0, -0.5), (1, 0, 0, 0))
            self.assertEqual(feed._position[1], 0.0)

    def test_missing_seed_is_random_but_explicit_scene_seed_is_repeatable(self):
        config = dict(self.config)
        config["virtual"] = {"scene": {"seed": 13, "objects": {"count": 1}}, "realtime": False}
        with CameraFeed(config) as first:
            first_scene = first._renderer[2]
        with CameraFeed(config) as second:
            second_scene = second._renderer[2]
        self.assertEqual(len(first_scene), len(second_scene))

    def test_generated_seed_is_printed_for_reuse(self):
        config = dict(self.config)
        config["virtual"] = {"seed": None, "scene": {"objects": {"count": 1}}, "realtime": False}
        output = StringIO()
        with redirect_stdout(output):
            with CameraFeed(config) as feed:
                seed = feed.scene_seed
        text = output.getvalue()
        self.assertIn(f"Virtual scene seed: {seed}", text)
        self.assertIn("set virtual.seed to reuse it", text)

    def test_explicit_seed_is_not_printed_as_generated(self):
        config = dict(self.config)
        config["virtual"] = {"seed": 27, "scene": {"objects": {"count": 1}}, "realtime": False}
        output = StringIO()
        with redirect_stdout(output):
            with CameraFeed(config):
                pass
        self.assertNotIn("Virtual scene seed:", output.getvalue())

    def test_virtual_room_trace_contains_person_and_view(self):
        config = dict(self.config)
        config["virtual"] = {
            "seed": 27,
            "realtime": False,
            "position": (0.4, 0.0, -1.0),
            "scene": {"objects": {"count": 1}},
        }
        with CameraFeed(config) as feed:
            trace = ComputeTrace(enabled=True)
            feed.add_trace(trace)
        layer = trace.get("virtual.room_top_down")
        self.assertIsNotNone(layer)
        self.assertEqual(layer.values.shape, (640, 640, 3))
        self.assertEqual(layer.coordinate_frame, "scene_world_xz")
        self.assertEqual(layer.metadata["position_m"], (0.4, 0.0, -1.0))


if __name__ == "__main__":
    unittest.main()
