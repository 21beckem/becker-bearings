"""CREStereo map integration trusts valid depth without changing OpenCV policy."""

from pathlib import Path
import sys
import unittest
import copy
from dataclasses import replace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from module.config import load_config
from module.depth_mapper import DepthResult
from module.ground_plane import FloorEstimate
from module.map_geometry import Pose2D
from module.obstacle_map import ObstacleMap


def one_point(height_m, confidence=2):
    disparity = np.zeros((101, 10), np.float32)
    confidence_map = np.zeros_like(disparity, np.uint8)
    row = round((1.0 - height_m) * 100)
    disparity[row, 6] = 10.0
    confidence_map[row, 6] = confidence
    # A separate floor-support pixel keeps the trusted-grid test realistic.
    disparity[100, 0] = 10.0
    confidence_map[100, 0] = 2
    q = np.array([[1, 0, 0, -6], [0, 1, 0, 0],
                  [0, 0, 0, 100], [0, 0, 10, 0]], np.float64)
    return DepthResult(disparity, confidence_map,
                       np.zeros_like(confidence_map), q, 48)


class TrustedDepthMapTests(unittest.TestCase):
    def setUp(self):
        self.config = load_config()
        self.trusted_config = copy.deepcopy(self.config)
        self.trusted_config["map"]["trusted_floor_min_cells"] = 1
        self.floor = FloorEstimate(
            np.array([0.0, -1.0, 0.0]), 1.0,
            np.diag([1.0, -1.0, 1.0]), True, True, 0.0, 100, 100)

    def test_one_low_obstacle_is_immediate_only_in_trusted_map(self):
        for confidence in (1, 2):
            with self.subTest(confidence=confidence):
                result = one_point(0.19, confidence)
                opencv = ObstacleMap(self.config)
                crestereo = ObstacleMap(self.trusted_config, trusted_depth=True)
                opencv.integrate(result, self.floor, Pose2D(), 0.0)
                crestereo.integrate(result, self.floor, Pose2D(), 0.0)
                self.assertEqual(opencv.cell_state(0.0, 1.0), "unknown")
                self.assertEqual(crestereo.cell_state(0.0, 1.0), "obstacle")
                self.assertEqual(opencv.settings["sample_stride"],
                                 self.config["map"]["sample_stride"])

    def test_trusted_policy_survives_local_reset(self):
        crestereo = ObstacleMap(self.trusted_config, trusted_depth=True)
        crestereo.reset_local(1)
        crestereo.integrate(one_point(0.19), self.floor, Pose2D(), 0.0)
        self.assertTrue(crestereo.trusted_depth)
        self.assertEqual(crestereo.cell_state(0.0, 1.0), "obstacle")

    def test_recent_usable_floor_allows_only_trusted_map_to_integrate(self):
        floor = replace(self.floor, fresh=False, stale_s=0.5)
        result = one_point(0.19)
        opencv = ObstacleMap(self.config)
        crestereo = ObstacleMap(self.trusted_config, trusted_depth=True)
        self.assertFalse(opencv.integrate(result, floor, Pose2D(), 0.5)["integrated"])
        self.assertTrue(crestereo.integrate(result, floor, Pose2D(), 0.5)["integrated"])
        self.assertEqual(crestereo.cell_state(0.0, 1.0), "obstacle")

    def test_unusable_floor_still_blocks_trusted_map(self):
        floor = replace(self.floor, fresh=False, usable=False,
                        rotation_grav_cam=None)
        crestereo = ObstacleMap(self.trusted_config, trusted_depth=True)
        update = crestereo.integrate(one_point(0.19), floor, Pose2D(), 0.5)
        self.assertFalse(update["integrated"])
        self.assertEqual(crestereo.cell_state(0.0, 1.0), "unknown")

    def test_no_current_floor_support_does_not_paint_obstacles(self):
        result = one_point(0.19)
        result.disparity[100, 0] = 0
        result.confidence[100, 0] = 0
        crestereo = ObstacleMap(self.trusted_config, trusted_depth=True)
        update = crestereo.integrate(result, self.floor, Pose2D(), 0.0)
        self.assertFalse(update["integrated"])
        self.assertEqual(update["floor_cells"], 0)
        self.assertEqual(update["obstacle_cells"], 0)
        self.assertEqual(crestereo.cell_state(0.0, 1.0), "unknown")

    def test_no_support_preserves_previous_cre_grid(self):
        crestereo = ObstacleMap(self.trusted_config, trusted_depth=True)
        good = one_point(0.19)
        first = crestereo.integrate(good, self.floor, Pose2D(), 0.0)
        self.assertTrue(first["integrated"])
        self.assertEqual(crestereo.cell_state(0.0, 1.0), "obstacle")

        bad = one_point(0.19)
        bad.disparity[100, 0] = 0
        bad.confidence[100, 0] = 0
        second = crestereo.integrate(bad, self.floor, Pose2D(), 0.5)
        self.assertFalse(second["integrated"])
        self.assertEqual(crestereo.cell_state(0.0, 1.0), "obstacle")

    def test_single_floor_point_becomes_free_without_inventing_obstacle(self):
        crestereo = ObstacleMap(self.trusted_config, trusted_depth=True)
        crestereo.integrate(one_point(0.0), self.floor, Pose2D(), 0.0)
        self.assertEqual(crestereo.cell_state(0.0, 1.0), "free")


if __name__ == "__main__":
    unittest.main()
