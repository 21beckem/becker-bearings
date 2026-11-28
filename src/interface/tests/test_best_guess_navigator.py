import unittest
from types import SimpleNamespace

import numpy as np

from compute.module.map_geometry import Pose2D
from compute.module.obstacle_map import ObstacleMap
from lenses.best_guess_navigator import BestGuessNavigatorLens


class BestGuessNavigatorLensTests(unittest.TestCase):
    def _lens(self):
        lens = BestGuessNavigatorLens()
        lens.start(None)
        return lens

    def test_lens_has_no_manual_settings(self):
        lens = self._lens()
        self.assertEqual(lens.manifest.settings, ())

    def test_clear_ahead_is_exposed_without_speech(self):
        states = np.full((40, 40), ObstacleMap.FREE, np.uint8)
        obstacle_map = SimpleNamespace(
            cell_m=0.1,
            side=40,
            origin_x_m=-2.0,
            origin_z_m=-2.0,
            settings={"min_range_m": 0.5, "max_range_m": 3.0},
            tracking_ok=True,
            pose=Pose2D(),
            state_grid=lambda: states,
        )
        snapshot = SimpleNamespace(
            timestamp_s=0.0,
            pose=Pose2D(),
            obstacle_map=obstacle_map,
        )
        lens = self._lens()

        first = lens.update(snapshot, None)
        second = lens.update(
            SimpleNamespace(timestamp_s=0.1, pose=Pose2D(), obstacle_map=obstacle_map),
            None,
        )

        self.assertEqual(first.header_text, "All clear: keep walking")
        self.assertEqual(first.speech, ())
        self.assertTrue(first.view_payload.clear_ahead)
        self.assertEqual(second.speech, ())


if __name__ == "__main__":
    unittest.main()
