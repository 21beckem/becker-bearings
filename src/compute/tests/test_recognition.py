import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from compute.module.recognition import (
    GeminiRecognitionService, ImageDetection, gemini_api_key,
    parse_detections, parse_env_value,
)
from compute.module.semantic_map import project_object


class RecognitionTests(unittest.TestCase):
    @staticmethod
    def _input(frame_id, timestamp_s=1.0, value=0):
        return SimpleNamespace(
            frame_id=frame_id,
            timestamp_s=timestamp_s,
            gray=np.full((8, 12), value, np.uint8),
        )

    @staticmethod
    def _output(frame_id, timestamp_s=1.0):
        return SimpleNamespace(
            frame_id=frame_id,
            timestamp_s=timestamp_s,
            result=SimpleNamespace(
                disparity=np.ones((8, 12), np.float32),
                confidence=np.full((8, 12), 2, np.uint8),
                Q=np.eye(4),
            ),
            floor=SimpleNamespace(usable=False),
            pose=SimpleNamespace(tracking_ok=True),
        )

    def test_local_env_parser_accepts_quotes_and_export_prefix(self):
        self.assertEqual(
            parse_env_value(
                "# private\nexport GEMINI_API_KEY='secret-value'\n", 
                "GEMINI_API_KEY",
            ),
            "secret-value",
        )

    def test_process_environment_takes_precedence_without_reading_file(self):
        with (patch.dict(os.environ, {"GEMINI_API_KEY": "process-key"}),
              patch("compute.module.recognition.Path.read_text",
                    side_effect=AssertionError("file must not be read"))):
            self.assertEqual(gemini_api_key(), "process-key")

    def test_local_env_file_is_used_when_process_environment_is_empty(self):
        with (patch.dict(os.environ, {}, clear=True),
              patch("compute.module.recognition.Path.read_text",
                    return_value="GEMINI_API_KEY=file-key\n")):
            self.assertEqual(gemini_api_key(), "file-key")

    def test_tool_arguments_use_documented_yx_box_order(self):
        frame_id, detections = parse_detections({
            "frame_id": 17,
            "objects": [
                {"name": "chair", "box_2d": [100, 200, 700, 800]},
                {"name": "unsupported", "box_2d": [0, 0, 1000, 1000]},
            ],
        })
        self.assertEqual(frame_id, 17)
        self.assertEqual(
            detections,
            (ImageDetection("chair", (100, 200, 700, 800)),),
        )

    def test_invalid_boxes_are_ignored_and_coordinates_are_clamped(self):
        _, detections = parse_detections({
            "frame_id": 3,
            "objects": [
                {"name": "person", "box_2d": [-10, 20, 1200, 900]},
                {"name": "chair", "box_2d": [500, 500, 400, 700]},
                {"name": "door", "box_2d": [0, 10, 500]},
            ],
        })
        self.assertEqual(
            detections,
            (ImageDetection("person", (0, 20, 1000, 900)),),
        )

    def test_box_is_projected_with_matching_depth_floor_and_pose(self):
        shape = (20, 30)
        disparity = np.ones(shape, np.float32)
        confidence = np.full(shape, 2, np.uint8)
        # With disparity=1 this maps pixel (x,y) to camera (x,y,1).
        q = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0],
            [0, 0, 0, 1],
            [0, 0, 1, 0],
        ], np.float64)
        snapshot = SimpleNamespace(
            result=SimpleNamespace(disparity=disparity,
                                   confidence=confidence, Q=q),
            floor=SimpleNamespace(usable=True,
                                  rotation_grav_cam=np.eye(3), height_m=0.0),
            pose=SimpleNamespace(x_m=2.0, z_m=3.0,
                                 yaw_rad=0.0, tracking_ok=True),
        )
        projected = project_object(
            snapshot, ImageDetection("door", (0, 0, 1000, 1000))
        )
        self.assertIsNotNone(projected)
        self.assertEqual(projected.name, "door")
        self.assertAlmostEqual(projected.z_m, 4.0)
        self.assertGreater(projected.x_m, 2.0)
        self.assertGreaterEqual(projected.length_m, 0.60)
        self.assertGreaterEqual(projected.width_m, 0.08)

    def test_projection_requires_tracking_and_floor_geometry(self):
        snapshot = SimpleNamespace(
            pose=SimpleNamespace(tracking_ok=False),
            floor=SimpleNamespace(usable=False),
        )
        self.assertIsNone(project_object(
            snapshot, ImageDetection("person", (0, 0, 1000, 1000))
        ))

    def test_service_throttles_encoding_and_keeps_only_latest_pending_frame(self):
        service = GeminiRecognitionService(
            api_key="test-key", interval_s=10.0
        )
        first = self._input(10, 1.0)
        second = self._input(11, 2.0, 255)

        service.submit(first)
        first_pending = service._pending
        service.submit(second)
        self.assertIs(service._pending, first_pending)

        # A skipped CREStereo frame is never submitted later after it is stale.
        service._last_queued_s = -float("inf")
        service.submit(second)
        self.assertIs(service._pending, first_pending)

        third = self._input(12, 3.0, 127)
        service.submit(third)
        self.assertEqual(service._pending.timestamp_s, 3.0)
        self.assertNotIn(first_pending.frame_id, service._contexts)
        self.assertEqual(len(service._contexts), 1)
        service.close()

    def test_results_publish_only_after_gemini_and_matching_depth_arrive(self):
        service = GeminiRecognitionService(api_key="test-key")
        service.submit(self._input(4))

        service._publish(4, ())
        self.assertEqual(service.latest().status, "waiting_depth")
        service.submit_depth(self._output(4))

        result = service.latest()
        self.assertEqual(result.status, "clear")
        self.assertEqual(result.frame_id, 4)
        self.assertEqual(result.received_frames, 1)
        service.close()

    def test_depth_can_finish_before_matching_gemini_result(self):
        service = GeminiRecognitionService(api_key="test-key")
        service.submit(self._input(7))
        service.submit_depth(self._output(7))
        self.assertEqual(service.latest().status, "queued")

        service._publish(7, ())
        self.assertEqual(service.latest().status, "clear")
        self.assertEqual(service.latest().frame_id, 7)
        service.close()

    def test_depth_for_a_skipped_crestereo_frame_is_ignored(self):
        service = GeminiRecognitionService(api_key="test-key")
        service.submit(self._input(20))
        service.submit_depth(self._output(21))
        self.assertNotIn(21, service._depth_outputs)
        service.close()

    def test_service_without_key_stays_disabled(self):
        service = GeminiRecognitionService(api_key="")
        service.start()
        self.assertEqual(service.latest().status, "disabled")
        self.assertFalse(service._thread.is_alive())
        service.close()

    def test_service_timeout_is_configurable_and_has_safe_minimum(self):
        service = GeminiRecognitionService(
            api_key="test-key", request_timeout_s=0.01
        )
        self.assertEqual(service.request_timeout_s, 1.0)
        service.close()


if __name__ == "__main__":
    unittest.main()
