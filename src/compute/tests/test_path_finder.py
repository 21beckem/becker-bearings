import unittest
from types import SimpleNamespace

import numpy as np

from module.destination_selector import Destination
from module.map_geometry import Pose2D
from module.obstacle_map import ObstacleMap
from module.path_finder import StraightShotPathFinder


class StraightShotPathFinderTests(unittest.TestCase):
    def _map(self, states):
        return SimpleNamespace(
            cell_m=0.1,
            origin_x_m=-2.0,
            origin_z_m=-2.0,
            settings={"min_range_m": 0.5},
            state_grid=lambda: states,
        )

    def test_returns_a_direct_path_through_free_floor(self):
        states = np.full((40, 40), ObstacleMap.FREE, np.uint8)
        plan = StraightShotPathFinder().find_path(
            self._map(states), Pose2D(), Destination(0.0, 1.5),
        )

        self.assertTrue(plan.valid)
        self.assertEqual(plan.reason, "straight shot")
        self.assertGreater(len(plan.points), 2)
        self.assertEqual(plan.points[0], (0.0, 0.0))
        self.assertEqual(plan.points[-1], (0.0, 1.5))

    def test_apartment_profile_allows_unknown_cells_but_open_space_does_not(self):
        states = np.zeros((40, 40), np.uint8)
        states[20:26, 20:21] = ObstacleMap.FREE
        states[29:, 20:21] = ObstacleMap.FREE
        obstacle_map = self._map(states)
        finder = StraightShotPathFinder()
        destination = Destination(0.0, 1.5)

        strict = finder.find_path(
            obstacle_map, Pose2D(), destination, profile="open_space"
        )
        apartment = finder.find_path(
            obstacle_map, Pose2D(), destination, profile="apartment"
        )

        self.assertFalse(strict.valid)
        self.assertTrue(apartment.valid)
        self.assertGreater(apartment.unknown_cells, 0)

    def test_known_obstacle_invalidates_the_straight_shot(self):
        states = np.full((40, 40), ObstacleMap.FREE, np.uint8)
        states[30, 20] = ObstacleMap.OBSTACLE

        plan = StraightShotPathFinder().find_path(
            self._map(states), Pose2D(), Destination(0.0, 1.5),
        )

        self.assertFalse(plan.valid)
        self.assertEqual(plan.reason, "straight path intersects known hazard")


if __name__ == "__main__":
    unittest.main()
