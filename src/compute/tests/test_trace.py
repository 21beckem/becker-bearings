"""Tests for optional compute trace provenance and immutability."""

from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from module.config import load_config
from module.depth_mapper import DepthMapper, DepthResult
from module.ground_plane import FloorEstimate, GroundPlaneEstimator
from module.image_tools import ImageTools
from module.map_geometry import Pose2D, sample_points
from module.obstacle_map import ObstacleMap
from module.point_cloud import PointCloud
from module.pose_tracker import PoseTracker
from module.trace import ComputeTrace, RejectionReason, TraceDisplayMode


def simple_result(width=20, height=20):
    focal_times_baseline = 100.0
    q = np.array([
        [1, 0, 0, 0],
        [0, 1, 0, 0],
        [0, 0, 0, focal_times_baseline],
        [0, 0, 1, 0],
    ], np.float64)
    disparity = np.full((height, width), focal_times_baseline, np.float32)
    confidence = np.full((height, width), 2, np.uint8)
    gray = np.zeros((height, width), np.uint8)
    return DepthResult(disparity, confidence, gray, q, 128)


class TraceTests(unittest.TestCase):
    def test_depth_palette_is_red_near_blue_far(self):
        disparity_colors = ImageTools.disparity_color_map(
            np.array([[1.0, 10.0]], np.float32), 10.0)[0]
        distance_colors = ImageTools.distance_color_map(
            np.array([[1.0, 10.0]], np.float32))[0]
        self.assertGreater(int(disparity_colors[1, 2]), int(disparity_colors[0, 2]))
        self.assertGreater(int(distance_colors[0, 2]), int(distance_colors[1, 2]))

    def test_disabled_trace_does_not_record(self):
        trace = ComputeTrace(enabled=False)
        self.assertIsNone(trace.record("ignored", np.ones(2), display_mode=None))
        self.assertEqual(trace.names, ())

    def test_layers_are_unique_and_read_only_copies(self):
        trace = ComputeTrace(enabled=True)
        values = np.array([1.0, 2.0])
        layer = trace.record("test.values", values, display_mode="info", stage="test")
        self.assertEqual(layer.display_mode, TraceDisplayMode.INFO)
        self.assertEqual(layer.display_group, "test")
        values[0] = 99
        self.assertEqual(layer.values.tolist(), [1.0, 2.0])
        self.assertFalse(layer.values.flags.writeable)
        with self.assertRaises(ValueError):
            trace.record("test.values", np.zeros(1), display_mode="info")

    def test_sample_points_trace_preserves_source_indices_and_rejections(self):
        result = simple_result(3, 2)
        result.disparity[0, 0] = 0
        result.confidence[0, 1] = 1
        trace = ComputeTrace(enabled=True)
        points, rows, cols = sample_points(
            result, 1, 0.5, 2.0, min_confidence=2, trace=trace,
            trace_name="test.sample")
        layer = trace.get("test.sample.points")
        self.assertEqual(len(points), 4)
        np.testing.assert_array_equal(layer.source_indices,
                                      np.column_stack((rows, cols)))
        np.testing.assert_array_equal(layer.accepted, np.ones(4, bool))
        self.assertEqual(layer.coordinate_frame, "camera")
        self.assertTrue(np.all(layer.rejection_reason == 0))

    def test_depth_trace_contains_raw_and_final_disparity(self):
        config = load_config()
        mapper = DepthMapper(config)
        image = np.zeros((480, 640, 3), np.uint8)
        trace = ComputeTrace(enabled=True)
        result = mapper.compute(image, image.copy(), trace=trace)
        self.assertIn("depth.disparity.raw", trace.names)
        raw_cloud = trace.get("depth.disparity.raw.cloud")
        self.assertEqual(raw_cloud.display_mode, TraceDisplayMode.POINT_CLOUD)
        self.assertEqual(raw_cloud.coordinate_frame, "camera")
        self.assertEqual(len(raw_cloud.color_values), len(raw_cloud.values))
        self.assertEqual(raw_cloud.color_max, mapper.max_disparity)
        self.assertIn("depth.disparity.final", trace.names)
        np.testing.assert_array_equal(
            trace.get("depth.disparity.final").values, result.disparity)
        self.assertIn("depth.rejection_reason", trace.names)

    def test_tracing_does_not_change_depth_output(self):
        config = load_config()
        mapper = DepthMapper(config)
        image = np.zeros((480, 640, 3), np.uint8)
        without_trace = mapper.compute(image, image.copy())
        with_trace = mapper.compute(image, image.copy(),
                                    trace=ComputeTrace(enabled=True))
        np.testing.assert_array_equal(without_trace.disparity,
                                      with_trace.disparity)
        np.testing.assert_array_equal(without_trace.confidence,
                                      with_trace.confidence)

    def test_floor_and_obstacle_stages_publish_trace_layers(self):
        config = load_config()
        result = simple_result()
        trace = ComputeTrace(enabled=True)
        floor = FloorEstimate(
            np.array([0.0, -1.0, 0.0]), 1.0,
            np.array([[1.0, 0.0, 0.0],
                      [0.0, -1.0, 0.0],
                      [0.0, 0.0, 1.0]]),
            fresh=True, usable=True, stale_s=0.0, inliers=100, candidates=100)
        grid = ObstacleMap(config)
        stats = grid.integrate(result, floor, Pose2D(tracking_ok=True), 0.0,
                               trace=trace)
        self.assertTrue(stats["integrated"])
        for name in (
                "obstacles.sample.points",
                "obstacles.points.camera",
                "obstacles.points.gravity",
                "obstacles.classification",
                "obstacles.edge_weights",
                "obstacles.state_grid"):
            self.assertIn(name, trace.names)
        self.assertEqual(
            trace.get("obstacles.state_grid").values.shape,
            grid.state_grid().shape)

    def test_floor_and_tracking_stages_publish_trace_layers(self):
        config = load_config()
        result = simple_result(60, 60)
        trace = ComputeTrace(enabled=True)
        floor = GroundPlaneEstimator(config).fit(result, 0.0, trace=trace)
        self.assertIn("floor.sample.points", trace.names)
        self.assertIn("floor.ransac.points", trace.names)
        self.assertIn("floor.estimate", trace.names)
        self.assertEqual(floor.candidates,
                         len(trace.get("floor.sample.points").values))

        tracker = PoseTracker(config)
        tracker.update(result, FloorEstimate(
            None, None, None, False, False, float("inf"), 0, 0), 0.0,
            trace=trace)
        self.assertIn("tracking.depth_mask", trace.names)
        self.assertIn("tracking.pose", trace.names)
        self.assertTrue(
            trace.get("tracking.pose").rejection_reason[0] &
            int(RejectionReason.TRACKING_REJECTED))

    def test_cloud_trace_records_acceptance_and_voxels(self):
        result = simple_result(4, 4)
        trace = ComputeTrace(enabled=True)
        cloud = PointCloud.from_depth(result, trace=trace)
        downsampled = cloud.downsample(0.02, trace=trace)
        self.assertGreater(len(cloud.points), 0)
        self.assertIn("cloud.candidate_mask", trace.names)
        self.assertIn("cloud.points", trace.names)
        cloud_layer = trace.get("cloud.points")
        np.testing.assert_array_equal(
            cloud_layer.color_values,
            result.disparity[
                cloud_layer.source_indices[:, 0], cloud_layer.source_indices[:, 1]
            ],
        )
        self.assertEqual(cloud_layer.color_max, result.max_disparity)
        self.assertIn("cloud.voxel_cells", trace.names)
        self.assertIn("cloud.downsampled_points", trace.names)
        self.assertEqual(len(downsampled.points),
                         len(trace.get("cloud.downsampled_points").values))

    def test_rejection_reason_is_bitmask(self):
        reason = (RejectionReason.FAR_HINT |
                  RejectionReason.EDGE_WEIGHTED)
        self.assertTrue(reason & RejectionReason.FAR_HINT)
        self.assertTrue(reason & RejectionReason.EDGE_WEIGHTED)


if __name__ == "__main__":
    unittest.main()
