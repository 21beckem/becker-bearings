import pathlib
import sys
import unittest
from types import SimpleNamespace

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from module.best_guess_navigator import (
    AdaptiveNavigator, select_best_guess_destination,
)
from module.map_geometry import Pose2D
from module.obstacle_map import ObstacleMap


class BestGuessNavigatorTests(unittest.TestCase):
    def _map(self, states, cell_m=0.1, origin=-2.0):
        return SimpleNamespace(
            cell_m=cell_m,
            side=states.shape[0],
            origin_x_m=origin,
            origin_z_m=origin,
            settings={"min_range_m": 0.5, "max_range_m": 3.0},
            tracking_ok=True,
            pose=Pose2D(),
            state_grid=lambda: states,
        )

    def test_prefers_a_far_forward_point_in_a_hallway(self):
        states = np.zeros((40, 40), np.uint8)
        # A two-cell-wide measured hallway extending forward from the pose.
        states[20:, 16:24] = ObstacleMap.FREE
        states[30, 23] = ObstacleMap.OBSTACLE
        selected = select_best_guess_destination(self._map(states))

        self.assertIsNotNone(selected.target)
        self.assertGreater(selected.target.forward_m, 1.8)
        self.assertLess(abs(selected.target.lateral_m), 0.25)
        self.assertLess(abs(selected.target.bearing_deg), 15.0)

    def test_does_not_choose_a_target_behind_a_blocking_wall(self):
        states = np.zeros((40, 40), np.uint8)
        states[20:, 16:24] = ObstacleMap.FREE
        # The direct corridor is blocked, but a measured right-hand opening
        # remains available around the end of the wall.
        states[26:, 22:34] = ObstacleMap.FREE
        states[25, 18:22] = ObstacleMap.OBSTACLE
        selected = select_best_guess_destination(self._map(states))

        self.assertIsNotNone(selected.target)
        self.assertGreater(selected.target.lateral_m, 0.2)
        self.assertGreater(selected.target.forward_m, 1.0)

    def test_previous_target_gets_hysteresis_bonus(self):
        states = np.zeros((40, 40), np.uint8)
        states[20:, 16:25] = ObstacleMap.FREE
        states[30, 23] = ObstacleMap.OBSTACLE
        first = select_best_guess_destination(self._map(states))
        self.assertIsNotNone(first.target)

        # The map is unchanged, so the selector should not jump to a different
        # equally plausible cell just because a later frame arrived.
        second = select_best_guess_destination(
            self._map(states), previous_target=first.target
        )
        self.assertAlmostEqual(second.target.x_m, first.target.x_m, places=6)
        self.assertAlmostEqual(second.target.z_m, first.target.z_m, places=6)

    def test_tracking_loss_returns_no_destination(self):
        states = np.full((40, 40), ObstacleMap.FREE, np.uint8)
        obstacle_map = self._map(states)
        obstacle_map.tracking_ok = False
        selected = select_best_guess_destination(obstacle_map)

        self.assertIsNone(selected.target)
        self.assertEqual(selected.reason, "tracking unavailable")

    def test_apartment_profile_accepts_green_floor_beyond_unknown_cells(self):
        states = np.zeros((40, 40), np.uint8)
        states[20:27, 16:24] = ObstacleMap.FREE
        # The far green patch is usable, but a narrow unknown gap separates it
        # from the camera. The original open-space profile rejects it.
        states[29:, 25:33] = ObstacleMap.FREE
        states[26, 20] = ObstacleMap.OBSTACLE
        obstacle_map = self._map(states)

        original = select_best_guess_destination(obstacle_map, profile="open_space")
        apartment = select_best_guess_destination(obstacle_map, profile="apartment")

        self.assertIsNone(original.target)
        self.assertIsNotNone(apartment.target)
        self.assertGreater(apartment.target.forward_m, 0.8)

    def test_default_selector_still_matches_original_open_space_profile(self):
        states = np.zeros((40, 40), np.uint8)
        states[20:, 16:24] = ObstacleMap.FREE
        obstacle_map = self._map(states)

        implicit = select_best_guess_destination(obstacle_map)
        explicit = select_best_guess_destination(obstacle_map, profile="open_space")

        self.assertEqual(implicit.target, explicit.target)

    def test_adaptive_selector_promotes_strict_mode_in_open_space(self):
        states = np.zeros((40, 40), np.uint8)
        states[20:, 10:30] = ObstacleMap.FREE
        adaptive = AdaptiveNavigator(profile_interval_s=1.0, history_size=4)
        obstacle_map = self._map(states)

        profiles = [
            adaptive.update(obstacle_map, timestamp_s=timestamp)[1]
            for timestamp in (0.0, 1.0, 2.0, 3.0)
        ]

        self.assertEqual(profiles[:3], ["apartment"] * 3)
        self.assertEqual(profiles[-1], "open_space")

    def test_adaptive_selector_stays_apartment_when_strict_path_is_unknown(self):
        states = np.zeros((40, 40), np.uint8)
        states[20:27, 16:24] = ObstacleMap.FREE
        states[29:, 25:33] = ObstacleMap.FREE
        states[26, 20] = ObstacleMap.OBSTACLE
        adaptive = AdaptiveNavigator(profile_interval_s=1.0, history_size=4)
        obstacle_map = self._map(states)

        results = [
            adaptive.update(obstacle_map, timestamp_s=timestamp)
            for timestamp in (0.0, 1.0, 2.0, 3.0, 4.0)
        ]

        self.assertTrue(all(profile == "apartment" for _, profile in results))
        self.assertTrue(all(result.target is not None for result, _ in results))

    def test_no_forward_obstacle_returns_clear_ahead(self):
        states = np.zeros((40, 40), np.uint8)
        states[20:, 16:24] = ObstacleMap.FREE
        selected = select_best_guess_destination(self._map(states), profile="apartment")

        self.assertIsNone(selected.target)
        self.assertTrue(selected.clear_ahead)
        self.assertEqual(selected.reason, "clear ahead")

    def test_tiny_green_patch_is_not_a_destination(self):
        states = np.zeros((40, 40), np.uint8)
        states[26, 20] = ObstacleMap.OBSTACLE
        states[29:31, 25:27] = ObstacleMap.FREE
        selected = select_best_guess_destination(self._map(states), profile="apartment")

        self.assertIsNone(selected.target)
        self.assertFalse(selected.clear_ahead)


if __name__ == "__main__":
    unittest.main()
