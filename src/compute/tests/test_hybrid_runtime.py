"""Priority map merging and nonblocking CREStereo frame handoff."""

from pathlib import Path
import sys
from threading import Event, Lock
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from module.map_geometry import Pose2D
from module.depth_mapper import DepthResult
from module.obstacle_map import ObstacleMapSnapshot
from module.runtime import ComputeRuntime, overlay_map
from module.trace import ComputeTrace


def map_snapshot(states, origin_x=0.0, origin_z=0.0):
    side = states.shape[0]
    empty = np.zeros_like(states, dtype=bool)
    return ObstacleMapSnapshot(
        settings={"clearance_width_m": 0.8, "min_range_m": 0.5},
        states=states, walked=empty.copy(), floor_evidence=empty.copy(),
        recent_obstacles=empty.copy(), pose=Pose2D(), tracking_ok=True,
        integrated_frames=1, remembered_cells=0, session_memory_cells=0,
        cell_m=1.0, side=side, origin_x_m=origin_x, origin_z_m=origin_z,
    )


class HybridRuntimeTests(unittest.TestCase):
    def test_recognition_input_and_depth_share_one_crestereo_frame_id(self):
        runtime = ComputeRuntime.__new__(ComputeRuntime)
        runtime._cre_lock = Lock()
        runtime._cre_busy = False
        runtime._cre_disabled = False
        runtime.trace_enabled = False
        runtime._cre_generation = 0
        runtime._cre_frame_id = 0
        runtime._cre_published = None
        runtime._cre_recognition_input = None
        runtime._cre_recognition_output = None
        runtime._cre_worker_generation = 0
        runtime.tracker = SimpleNamespace(map_epoch=0)
        inference_started = Event()
        release = Event()

        class Depth:
            def prepare(self, left, right):
                return left + 4, right + 4

            def compute_prepared(self, left, right):
                inference_started.set()
                release.wait(2)
                return SimpleNamespace(
                    disparity=np.full(left.shape, 2, np.float32),
                    confidence=np.full(left.shape, 2, np.uint8),
                    gray=left,
                    Q=np.eye(4),
                    max_disparity=16,
                )

        runtime._cre_depth = Depth()
        runtime._cre_ground = SimpleNamespace(
            fit=lambda result, timestamp: "matched floor"
        )
        runtime._cre_grid = SimpleNamespace(
            integrate=lambda *args: None,
            snapshot=lambda: map_snapshot(np.zeros((4, 4), np.uint8)),
        )
        pose = Pose2D(1.0, 2.0)
        runtime._start_cre(
            np.array([[1, 2]], np.uint8),
            np.array([[3, 4]], np.uint8),
            5.0,
            pose,
        )

        self.assertTrue(inference_started.wait(2))
        frame_input = runtime._cre_recognition_input
        self.assertIsNotNone(frame_input)
        self.assertEqual(frame_input.frame_id, 0)
        np.testing.assert_array_equal(frame_input.gray, [[5, 6]])
        self.assertFalse(frame_input.gray.flags.writeable)
        self.assertIsNone(runtime._cre_recognition_output)

        release.set()
        deadline = time.monotonic() + 2
        while (runtime._cre_recognition_output is None and
               time.monotonic() < deadline):
            time.sleep(0.01)
        frame_output = runtime._cre_recognition_output
        self.assertIsNotNone(frame_output)
        self.assertEqual(frame_output.frame_id, frame_input.frame_id)
        self.assertEqual(frame_output.timestamp_s, frame_input.timestamp_s)
        self.assertIs(frame_output.pose, pose)
        np.testing.assert_array_equal(frame_output.result.gray, frame_input.gray)

    def test_trace_contains_only_published_cre_grid_before_overlay(self):
        runtime = ComputeRuntime.__new__(ComputeRuntime)
        runtime._cre_lock = Lock()
        runtime._cre_generation = 0
        opencv = map_snapshot(np.full((4, 4), 1, np.uint8))
        cre_states = np.zeros((4, 4), np.uint8)
        cre_states[1, 1] = 2
        crestereo = map_snapshot(cre_states)
        runtime.grid = SimpleNamespace(
            snapshot=lambda: opencv,
            settings={"evidence_ttl_s": 10, "floor_evidence_ttl_s": 12,
                      "danger_ttl_s": 2.5},
        )
        disparity = np.array([[0, 4], [8, 12]], np.float32)
        cloud = SimpleNamespace(
            points=np.array([[0.1, 0.2, 1.0]], np.float32),
            disparity=np.array([8], np.float32), max_disparity=16)
        runtime._cre_published = (0, 2.0, crestereo, disparity, 16, cloud)
        trace = ComputeTrace(1, 2.5, enabled=True)

        merged = runtime._merged_map(2.5, trace)
        layer = trace.get("crestereo.state_grid")
        self.assertIsNotNone(layer)
        np.testing.assert_array_equal(layer.values, cre_states)
        self.assertEqual(merged.states[1, 1], 2)
        self.assertEqual(merged.states[0, 0], 1)
        self.assertEqual(layer.metadata["source_timestamp_s"], 2.0)
        self.assertEqual(layer.metadata["age_s"], 0.5)
        self.assertEqual(layer.metadata["color_map"], "map_states")
        self.assertFalse(layer.values.flags.writeable)
        disparity_layer = trace.get("crestereo.disparity")
        np.testing.assert_array_equal(disparity_layer.values, disparity)
        self.assertEqual(disparity_layer.metadata["color_map"], "disparity")
        self.assertEqual(disparity_layer.metadata["max_disparity"], 16)
        self.assertEqual(disparity_layer.metadata["age_s"], 0.5)
        self.assertFalse(disparity_layer.values.flags.writeable)
        points_layer = trace.get("crestereo.points")
        np.testing.assert_array_equal(points_layer.values, cloud.points)
        np.testing.assert_array_equal(points_layer.color_values, cloud.disparity)
        self.assertEqual(points_layer.coordinate_frame, "camera")
        self.assertEqual(points_layer.color_max, 16)
        self.assertEqual(points_layer.metadata["age_s"], 0.5)
        self.assertFalse(points_layer.values.flags.writeable)

        expired_trace = ComputeTrace(2, 20.0, enabled=True)
        runtime._merged_map(20.0, expired_trace)
        self.assertIsNone(expired_trace.get("crestereo.state_grid"))
        self.assertIsNone(expired_trace.get("crestereo.disparity"))
        self.assertIsNone(expired_trace.get("crestereo.points"))

    def test_worker_builds_cloud_from_its_own_depth_result(self):
        runtime = ComputeRuntime.__new__(ComputeRuntime)
        runtime.trace_enabled = True
        runtime._cre_lock = Lock()
        runtime._cre_busy = True
        runtime._cre_generation = 0
        runtime._cre_published = None
        runtime._cre_worker_generation = 0
        q = np.array([[1, 0, 0, 0], [0, 1, 0, 0],
                      [0, 0, 0, 100], [0, 0, 1, 0]], np.float64)
        result = DepthResult(
            disparity=np.array([[10, 20]], np.float32),
            confidence=np.array([[2, 2]], np.uint8),
            gray=np.zeros((1, 2), np.uint8), Q=q, max_disparity=32)
        runtime._cre_depth = SimpleNamespace(compute=lambda left, right: result)
        runtime._cre_ground = SimpleNamespace(fit=lambda result, timestamp: object())
        runtime._cre_grid = SimpleNamespace(
            integrate=lambda *args: None,
            snapshot=lambda: map_snapshot(np.zeros((4, 4), np.uint8)),
        )

        runtime._process_cre(None, None, 1.0, Pose2D(), 0, 0)
        published = runtime._cre_published
        self.assertIsNotNone(published)
        cloud = published[5]
        np.testing.assert_allclose(cloud.points[:, 2], [10.0, 5.0])
        np.testing.assert_array_equal(cloud.disparity, [10, 20])
        self.assertFalse(cloud.points.flags.writeable)
        self.assertFalse(cloud.disparity.flags.writeable)

    def test_config_flag_disables_crestereo_worker(self):
        with (patch("module.runtime.DepthMapper"),
              patch("module.runtime.GroundPlaneEstimator"),
              patch("module.runtime.PoseTracker"),
              patch("module.runtime.ObstacleMap"),
              patch("module.runtime.Thread") as thread):
            runtime = ComputeRuntime({"depth": {
                "enable_crestero": False, "model": "unused.onnx"}},
                trace_enabled=False)
            runtime._start_cre(np.zeros((1, 1), np.uint8),
                               np.zeros((1, 1), np.uint8), 0.0, Pose2D())
        self.assertTrue(runtime._cre_disabled)
        self.assertFalse(runtime._cre_busy)
        thread.assert_not_called()

    def test_cre_known_cells_override_in_world_coordinates(self):
        opencv = map_snapshot(np.full((4, 4), 1, np.uint8))
        cre_states = np.zeros((4, 4), np.uint8)
        cre_states[1, 0] = 2
        cre_states[2, 1] = 1
        crestereo = map_snapshot(cre_states, origin_x=1.0)
        opencv.states[2, 2] = 2
        crestereo.floor_evidence[1, 0] = True
        merged = overlay_map(opencv, crestereo)
        self.assertEqual(merged.states[1, 1], 2)
        self.assertEqual(merged.states[1, 0], 1)
        self.assertEqual(merged.states[2, 2], 1)
        self.assertTrue(merged.floor_evidence[1, 1])
        self.assertFalse(merged.states.flags.writeable)
        self.assertEqual(opencv.states[1, 1], 1)

    def test_busy_worker_skips_frames_and_uses_captured_opencv_pose(self):
        runtime = ComputeRuntime.__new__(ComputeRuntime)
        runtime._cre_lock = Lock()
        runtime._cre_busy = False
        runtime._cre_disabled = False
        runtime.trace_enabled = False
        runtime._cre_generation = 0
        runtime._cre_published = None
        runtime._cre_worker_generation = 0
        runtime.tracker = SimpleNamespace(map_epoch=0)
        started, release, done = Event(), Event(), Event()
        calls = []

        class Depth:
            def compute(self, left, right):
                started.set()
                release.wait(2)
                calls.append((left.copy(), right.copy()))
                return SimpleNamespace(
                    disparity=np.array([[3]], np.float32), max_disparity=16)

        class Ground:
            def fit(self, result, timestamp):
                return object()

        class Grid:
            def integrate(self, result, floor, pose, timestamp):
                calls.append((pose, timestamp))

            def snapshot(self):
                done.set()
                return "cre map"

        runtime._cre_depth = Depth()
        runtime._cre_ground = Ground()
        runtime._cre_grid = Grid()
        pose = Pose2D(1.0, 2.0)
        left = np.array([[1]], np.uint8)
        right = np.array([[2]], np.uint8)
        runtime._start_cre(left, right, 3.0, pose)
        self.assertTrue(started.wait(2))
        left[0, 0] = 9
        runtime._start_cre(left, right, 4.0, Pose2D(9.0, 9.0))
        release.set()
        self.assertTrue(done.wait(2))
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0][0][0, 0], 1)
        self.assertIs(calls[1][0], pose)
        self.assertEqual(calls[1][1], 3.0)

    def test_old_epoch_result_cannot_publish(self):
        runtime = ComputeRuntime.__new__(ComputeRuntime)
        runtime._cre_lock = Lock()
        runtime._cre_busy = True
        runtime.trace_enabled = False
        runtime._cre_generation = 2
        runtime._cre_published = None
        runtime._cre_worker_generation = 1
        runtime._cre_depth = SimpleNamespace(compute=lambda left, right:
            SimpleNamespace(disparity=np.array([[3]], np.float32), max_disparity=16))
        runtime._cre_ground = SimpleNamespace(fit=lambda result, timestamp: object())
        runtime._cre_grid = SimpleNamespace(
            reset_local=lambda epoch: None,
            integrate=lambda *args: None,
            snapshot=lambda: "old map",
        )
        runtime._process_cre(None, None, 1.0, Pose2D(), 1, 0)
        self.assertIsNone(runtime._cre_published)
        self.assertFalse(runtime._cre_busy)


if __name__ == "__main__":
    unittest.main()
