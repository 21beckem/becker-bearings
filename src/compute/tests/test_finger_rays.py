import pathlib
import sys
import unittest
import math
from types import SimpleNamespace

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from module.depth_mapper import DepthResult
from module.finger_rays import analyze_finger_sectors
from module.ground_plane import FloorEstimate


class FingerRayAnalysisTests(unittest.TestCase):
    def _frame(self):
        # A one-metre object in each of four angular sectors. The second row
        # sits above the floor plane; the first row is floor-like support.
        width, height, focal, baseline = 4, 2, 1.0, 1.0
        q = np.array([
            [1, 0, 0, -1.5],
            [0, 1, 0, 0],
            [0, 0, 0, focal],
            [0, 0, 1 / baseline, 0],
        ], np.float64)
        disparity = np.ones((height, width), np.float32)
        confidence = np.full((height, width), 2, np.uint8)
        gray = np.zeros((height, width), np.uint8)
        return DepthResult(disparity, confidence, gray, q, 16)

    def _floor(self):
        return FloorEstimate(
            normal_cam=np.array([0.0, -1.0, 0.0]),
            height_m=0.0,
            rotation_grav_cam=np.eye(3),
            fresh=True,
            usable=True,
            stale_s=0.0,
            inliers=10,
            candidates=10,
        )

    def _map(self, distance=None):
        return SimpleNamespace(
            settings={
                "min_range_m": 0.5,
                "max_range_m": 3.0,
                "floor_height_tol_m": 0.05,
                "obstacle_max_height_m": 2.0,
                "hole_min_below_m": 0.20,
            },
            tracking_ok=True,
            nearest_obstacle=lambda **_kwargs: distance,
        )

    def test_map_distance_is_split_into_four_equal_sectors(self):
        analysis = analyze_finger_sectors(
            self._frame(), self._map(1.0), 3.0)
        self.assertEqual(len(analysis.sectors), 4)
        self.assertTrue(all(sector.source == "map" for sector in analysis.sectors))
        self.assertTrue(all(sector.nearest_distance_m is not None
                            for sector in analysis.sectors))

    def test_inner_and_outer_widths_are_symmetric_and_control_fov(self):
        analysis = analyze_finger_sectors(
            self._frame(), self._map(), 3.0,
            inner_width_percent=25.0, outer_width_percent=12.5)
        camera_hfov = math.degrees(2.0 * math.atan(2.0))
        inner = camera_hfov * 0.25
        outer = camera_hfov * 0.125
        effective = 2.0 * (inner + outer)
        self.assertAlmostEqual(analysis.hfov_deg, effective)
        self.assertEqual(
            [(round(s.start_deg, 3), round(s.end_deg, 3))
             for s in analysis.sectors],
            [(round(-effective / 2.0, 3), round(-inner, 3)),
             (round(-inner, 3), 0.0),
             (0.0, round(inner, 3)),
             (round(inner, 3), round(effective / 2.0, 3))],
        )

    def test_distance_gap_growth_makes_far_bands_wider(self):
        analysis = analyze_finger_sectors(
            self._frame(), self._map(), 3.0, distance_gap_growth=2.0)
        widths = np.diff([
            analysis.min_range_m,
            *analysis.distance_boundaries_m,
            analysis.max_range_m,
        ])
        self.assertTrue(np.allclose(widths[1:] / widths[:-1], 2.0))

    def test_sector_widths_cannot_exceed_camera_fov(self):
        with self.assertRaises(ValueError):
            analyze_finger_sectors(
                self._frame(), self._map(), 3.0,
                inner_width_percent=30.0, outer_width_percent=25.0)

    def test_floor_depth_does_not_trigger_a_sector(self):
        analysis = analyze_finger_sectors(
            self._frame(), self._map(), 3.0)
        self.assertTrue(all(sector.nearest_distance_m is None
                            for sector in analysis.sectors))

    def test_palm_mode_is_represented_by_five_slots(self):
        analysis = analyze_finger_sectors(
            self._frame(), self._map(), 3.0, slot_count=5)
        self.assertEqual(analysis.slot_count, 5)


if __name__ == "__main__":
    unittest.main()
