"""Regression fixtures for floor completion before the final depth clipping."""

import unittest
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from module.camera_feed import CameraFeed
from module.config import load_config
from module.depth_mapper import DepthMapper
from module.floor_completion import floor_patch
from module.floor_depth_infill import FloorDepthInfill, _StepEvidence, _step_evidence
from module.ground_plane import GroundPlaneEstimator


class FloorCompletionTests(unittest.TestCase):
    def _recorded_depth(self, mapper, recording, frame_index):
        path = Path(__file__).resolve().parents[1] / "recordings" / f"{recording}.avi"
        if not path.is_file():
            self.skipTest(f"{recording} replay is unavailable")
        capture = cv2.VideoCapture(str(path))
        try:
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            ok, frame = capture.read()
        finally:
            capture.release()
        self.assertTrue(ok, f"could not read {recording} frame {frame_index}")
        return mapper.compute(*CameraFeed.split_frame(frame, rotate_180=True))

    def test_joins_textureless_tile_interiors_and_clips_a_closer_surface(self):
        rows, cols = np.indices((180, 270))
        left = (75 + 50 * ((rows // 35 + cols // 39) % 2)).astype(np.uint8)
        right = np.roll(left, -8, axis=1)
        texture = np.random.default_rng(17).integers(25, 220, (48, 42), dtype=np.uint8)
        left[83:131, 135:177] = texture
        right[83:131, 119:161] = texture
        disparity = np.full(left.shape, 8, np.float32)
        visible = cols >= 8

        patch = floor_patch(left, right, disparity, visible, np.zeros_like(visible))

        self.assertGreater(patch[42:55, 51:64].mean(), 0.99)
        self.assertLess(patch[91:123, 144:168].mean(), 0.05)
        self.assertFalse(patch[:, :8].any())

    def test_blank_images_cannot_seed_a_floor_patch(self):
        image = np.full((180, 270), 90, np.uint8)
        visible = np.ones(image.shape, bool)
        disparity = np.full(image.shape, 8, np.float32)
        patch = floor_patch(image, image, disparity, visible, np.zeros_like(visible))
        self.assertFalse(patch.any())

    def test_horizontal_texture_cannot_override_a_possible_step(self):
        rows = np.indices((180, 270))[0]
        gray = (70 + 90 * (rows // 18 % 2)).astype(np.uint8)
        measured_floor = np.ones_like(gray, dtype=bool)
        disparity = np.full(gray.shape, 9, np.float32)
        result = floor_patch(gray, gray, disparity, measured_floor, measured_floor,
                             minimum_stereo_support=(0.075, 0.40))
        self.assertFalse(result.any())

    def test_grate_slits_have_floor_on_both_sides_of_the_lines(self):
        rows, cols = np.indices((240, 320))
        slits = (rows >= 105) & (rows < 200) & ((rows - 105) % 45 < 5)
        gray = (140 - 90 * slits + 10 * (cols // 31 % 2)).astype(np.uint8)
        raised = np.zeros_like(slits)
        floor = (cols % 3 == 0) & ~slits

        evidence, _, crossing = _step_evidence(gray, raised, slits, floor)
        self.assertIs(evidence, _StepEvidence.RISERS)
        self.assertTrue(crossing)

        lowered = rows > 160
        evidence, _, crossing = _step_evidence(gray, raised, slits | lowered, floor & ~lowered)
        self.assertIs(evidence, _StepEvidence.RISERS)
        self.assertFalse(crossing)

    def test_broad_lower_surface_remains_outside_the_patch(self):
        rows, cols = np.indices((180, 270))
        left = (75 + 50 * ((rows // 35 + cols // 39) % 2)).astype(np.uint8)
        right = np.roll(left, -12, axis=1)
        depression = np.s_[65:130, 125:188]
        texture = np.random.default_rng(16).integers(25, 220, (65, 63), dtype=np.uint8)
        left[depression] = texture
        right[65:130, 121:184] = texture
        disparity = np.full(left.shape, 12, np.float32)
        measured = disparity.copy()
        measured[depression] = 4
        sunken = measured < disparity
        visible = cols >= 12
        patch = floor_patch(left, right, disparity, visible, visible & ~sunken,
                            measured, np.zeros_like(sunken), sunken)
        self.assertLess(patch[75:120, 138:175].mean(), 0.05)
        self.assertGreater(patch[80:115, 74:112].mean(), 0.95)

    def test_reference_tile_frame_matches_rug_continuity_in_the_open_floor(self):
        config = load_config()
        mapper = DepthMapper(config)
        scenes = (
            ("tile-floor-with-people", 50, np.s_[130:206, 30:97]),
            ("tile-floor-with-people", 95, np.s_[130:207, 54:138]),
            ("tile-floor-with-people", 150, np.s_[133:224, 24:238]),
            ("tile-floor-with-people", 340, np.s_[133:224, 24:238]),
            ("tile-floor-with-people", 350, np.s_[133:224, 24:238]),
            ("tile-floor-with-people", 440, np.s_[133:224, 24:238]),
            # The open floor region spans both sides of the dark tile band.
            ("tile-floor-with-people", 620, np.s_[74:150, 55:217]),
            ("tile-floor-with-people", 623, np.s_[74:150, 55:217]),
            ("tile-floor-with-people", 624, np.s_[74:150, 55:217]),
            ("tile-floor-with-people", 625, np.s_[74:150, 55:217]),
            ("tile-floor-with-people", 750, np.s_[133:224, 24:238]),
            ("tile-hallway", 1010, np.s_[155:208, 76:154]),
            ("tile-hallway", 1012, np.s_[155:208, 76:154]),
            ("tile-hallway", 1015, np.s_[155:208, 76:154]),
            ("hallway-with-brick-walls-and-benches", 550, np.s_[140:230, 30:260]),
        )
        continuity = []
        for recording, frame_index, open_floor in scenes:
            raw = self._recorded_depth(mapper, recording, frame_index)
            filled = FloorDepthInfill(config).fill(raw)
            normal, height, _ = GroundPlaneEstimator(config).propose(raw)
            plane = np.append(normal, height) @ raw.Q
            rows, cols = np.ogrid[:raw.gray.shape[0], :raw.gray.shape[1]]
            predicted = -(plane[0] * cols + plane[1] * rows + plane[3]) / plane[2]
            displayed = (filled.confidence == 2) | np.asarray(filled.inferred_floor, dtype=bool)
            continuity.append(float(np.mean((displayed &
                                             (np.abs(filled.disparity - predicted) < 0.65))[open_floor])))
        rug = continuity[-1]
        self.assertGreaterEqual(rug, 0.93)
        for (_, frame_index, _), tile in zip(scenes, continuity[:-1]):
            with self.subTest(frame=frame_index):
                self.assertGreaterEqual(tile, rug - 0.05)

    def test_floor_completion_stops_at_a_hallway_wall(self):
        config = load_config()
        mapper = DepthMapper(config)
        for index, wall, floor in (
                (280, np.s_[60:101, 112:218], np.s_[165:218, 37:88]),
                (300, np.s_[65:142, 161:247], np.s_[140:218, 31:104]),
                (320, np.s_[82:153, 201:242], np.s_[102:226, 37:147])):
            with self.subTest(frame=index):
                raw = self._recorded_depth(mapper, "tile-hallway", index)
                result = FloorDepthInfill(config).fill(raw)
                self.assertIsNotNone(result.inferred_floor)
                self.assertLess(result.inferred_floor[wall].mean(), 0.10)
                self.assertGreater(result.inferred_floor[floor].mean(), 0.48)

    def test_fill_preserves_open_tile_on_the_camera_side_of_stairs(self):
        config = load_config()
        mapper = DepthMapper(config)
        raw = self._recorded_depth(mapper, "approaching-and-going-up-tile-stairs", 466)
        result = FloorDepthInfill(config).fill(raw)
        self.assertIsNotNone(result.inferred_floor)
        self.assertGreater(result.inferred_floor[165:233, 38:240].mean(), 0.55)
        self.assertFalse(result.inferred_floor[:100].any())

    def test_repeated_stair_risers_block_the_connected_fill(self):
        config = load_config()
        mapper = DepthMapper(config)
        for recording, frame in (
                ("approaching-and-going-up-tile-stairs", 375),
                ("approaching-and-going-up-tile-stairs", 480),
                ("approaching-and-going-up-tile-stairs", 535),
                ("approaching-and-going-up-tile-stairs", 540),
                ("approaching-and-going-up-tile-stairs", 592),
                ("concrete-stairs-with-fencelike-railing-going-down", 530),
                ("concrete-stairs-with-fencelike-railing-going-down", 547),
                ("concrete-stairs-with-fencelike-railing-going-down", 603),
                ("concrete-stairs-with-fencelike-railing-going-down", 618),
                ("wide-tile-staircase-up-and-down", 330),
                ("wide-tile-staircase-up-and-down", 360)):
            with self.subTest(recording=recording, frame=frame):
                raw = self._recorded_depth(mapper, recording, frame)
                self.assertIs(FloorDepthInfill(config).fill(raw), raw)

    def test_recent_floor_helps_reacquire_a_plane_from_current_stereo(self):
        config = load_config()
        mapper = DepthMapper(config)
        current = FloorDepthInfill(config)
        expired = FloorDepthInfill(config)
        for index in range(326, 330):
            previous = self._recorded_depth(mapper, "tile-floor-with-people", index)
            current.fill(previous, index / 25)
            expired.fill(previous, index / 25)
        raw = self._recorded_depth(mapper, "tile-floor-with-people", 330)
        self.assertIs(FloorDepthInfill(config).fill(raw), raw)
        result = current.fill(raw, 330 / 25)
        self.assertGreater(result.inferred_floor[133:224, 24:238].mean(), 0.5)
        self.assertIs(expired.fill(raw, 330 / 25 + 0.3), raw)
        blank = replace(raw, confidence=np.zeros_like(raw.confidence))
        self.assertIs(current.fill(blank, 331 / 25), blank)

    def test_a_recent_plane_does_not_recover_infill_on_stair_treads(self):
        config = load_config()
        mapper = DepthMapper(config)
        for recording, last in (
                ("approaching-and-going-up-tile-stairs", 550),
                ("wide-tile-staircase-up-and-down", 1145)):
            with self.subTest(recording=recording, frame=last):
                infill = FloorDepthInfill(config)
                for index in range(last - 30, last, 5):
                    previous = self._recorded_depth(mapper, recording, index)
                    infill.fill(previous, index / 25)
                raw = self._recorded_depth(mapper, recording, last)
                self.assertIs(infill.fill(raw, last / 25), raw)
