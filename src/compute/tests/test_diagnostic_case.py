"""Tests for the opt-in CREStereo diagnostic-case exporter."""

import json
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from module.diagnostic_case import export_diagnostic_case
from module.trace import ComputeTrace


class DiagnosticCaseTests(unittest.TestCase):
    def test_export_contains_inputs_trace_and_classified_artifacts(self):
        trace = ComputeTrace(frame_id=12, timestamp_s=0.5, enabled=True)
        trace.record(
            "crestereo.disparity", np.array([[1.0, 0.0], [2.0, 3.0]], np.float32),
            display_mode="image", metadata={"max_disparity": 16},
        )
        points = np.array([[0.1, 0.2, 1.0], [0.2, 0.3, 2.0]], np.float32)
        trace.record(
            "crestereo.points", points, display_mode="point-cloud",
            color_values=np.array([4.0, 8.0], np.float32), color_max=16,
            coordinate_frame="camera",
        )
        trace.record(
            "crestereo.classified_points", points, display_mode="point-cloud",
            color_values=np.array([1, 2], np.uint8), color_max=5,
            coordinate_frame="camera", metadata={"classification_counts": {"floor": 1}},
        )
        snapshot = SimpleNamespace(timestamp_s=0.5, trace=trace)
        current_left = np.full((2, 2, 3), 10, np.uint8)
        current_right = np.full((2, 2, 3), 20, np.uint8)
        source_trace = ComputeTrace(frame_id=11, timestamp_s=0.4, enabled=True)
        source_trace.record(
            "obstacles.points.camera", points, display_mode="point-cloud",
            source_indices=np.array([[0, 0], [1, 1]], np.int64),
            coordinate_frame="camera",
        )

        directory = Path(".test-diagnostic-case")
        if directory.exists():
            shutil.rmtree(directory)
        try:
            case_dir = export_diagnostic_case(
                directory, snapshot=snapshot,
                current_left=current_left, current_right=current_right,
                crestereo_inputs=(0.4, current_left, current_right),
                config={"depth": {"model": "missing.onnx"}}, source_frame=42,
                crestereo_trace=source_trace,
            )
            self.assertTrue((case_dir / "left_raw.png").is_file())
            self.assertTrue((case_dir / "crestereo_left_raw.png").is_file())
            self.assertTrue((case_dir / "crestereo_disparity.png").is_file())
            self.assertTrue((case_dir / "crestereo_point_cloud.ply").is_file())
            self.assertTrue((case_dir / "crestereo_classified_point_cloud.ply").is_file())
            self.assertTrue((case_dir / "crestereo_classified_cloud.png").is_file())
            self.assertTrue((case_dir / "trace.npz").is_file())
            self.assertTrue((case_dir / "report.md").is_file())

            metadata = json.loads((case_dir / "metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(metadata["schema_version"], 1)
            self.assertEqual(metadata["source_frame"], 42)
            self.assertEqual(metadata["inputs"]["crestereo_source"]["timestamp_s"], 0.4)
            self.assertIn("crestereo.classified_points", metadata["trace_layers"])
            self.assertIn("obstacles.points.camera", metadata["crestereo_trace"]["layers"])
            self.assertEqual(
                metadata["artifacts"]["crestereo_classified_cloud_image"],
                "crestereo_classified_cloud.png")
            with np.load(case_dir / "trace.npz") as archive:
                self.assertIn(
                    "display__crestereo__classified_points__color_values", archive.files)
                self.assertIn(
                    "crestereo__obstacles__points__camera__source_indices",
                    archive.files)
        finally:
            if directory.exists():
                shutil.rmtree(directory)


if __name__ == "__main__":
    unittest.main()
