import unittest
from types import SimpleNamespace

import numpy as np

from module.destination_selector import Destination
from module.map_geometry import Pose2D
from module.obstacle_map import ObstacleMap
from module.path_finder import LocalPathFinder, StraightShotPathFinder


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


class LocalPathFinderTests(unittest.TestCase):
    def _map(self, states):
        return SimpleNamespace(
            cell_m=0.1,
            origin_x_m=-2.0,
            origin_z_m=-2.0,
            settings={"min_range_m": 0.5},
            state_grid=lambda: states,
        )

    def test_routes_around_a_known_obstacle(self):
        states = np.zeros((40, 40), np.uint8)
        states[20:30, 20] = ObstacleMap.OBSTACLE
        destination = Destination(0.0, 1.5)

        plan = LocalPathFinder().find_path(
            self._map(states), Pose2D(), destination,
        )

        self.assertTrue(plan.valid)
        self.assertEqual(plan.reason, "local path")
        self.assertGreater(len(plan.points), 2)
        self.assertEqual(plan.points[0], (0.0, 0.0))
        self.assertEqual(plan.points[-1], (0.0, 1.5))
        self.assertGreater(plan.unknown_cells, 0)

    def test_treats_unknown_cells_as_safe(self):
        states = np.zeros((40, 40), np.uint8)

        plan = LocalPathFinder().find_path(
            self._map(states), Pose2D(), Destination(0.0, 1.5),
        )

        self.assertTrue(plan.valid)
        self.assertGreater(plan.unknown_cells, 0)

    def test_known_hazard_wall_can_make_destination_unreachable(self):
        states = np.zeros((40, 40), np.uint8)
        states[25, :] = ObstacleMap.OBSTACLE

        plan = LocalPathFinder().find_path(
            self._map(states), Pose2D(), Destination(0.0, 1.5),
        )

        self.assertFalse(plan.valid)
        self.assertEqual(plan.reason, "no local path")

    def test_does_not_cut_through_a_diagonal_corner(self):
        states = np.zeros((40, 40), np.uint8)
        states[20, 21] = ObstacleMap.OBSTACLE
        states[21, 20] = ObstacleMap.OBSTACLE

        plan = LocalPathFinder().find_path(
            self._map(states), Pose2D(), Destination(0.2, 0.2),
        )

        self.assertTrue(plan.valid)
        self.assertGreater(len(plan.points), 2)

    def test_prefers_clearance_when_a_small_detour_avoids_a_hazard(self):
        states = np.zeros((40, 40), np.uint8)
        # The destination is to the left of this wall. The shortest route runs
        # immediately beside its left edge; a slightly wider left detour keeps
        # more clearance without choosing the opposite side of the wall.
        states[22:31, 18:23] = ObstacleMap.OBSTACLE
        destination = Destination(-0.5, 1.8)

        plan = LocalPathFinder().find_path(
            self._map(states), Pose2D(), destination,
        )

        self.assertTrue(plan.valid)
        self.assertGreater(len(plan.points), 2)
        # The selected route should not run along the obstacle's left edge.
        self.assertTrue(any(x_m < -0.5 for x_m, _ in plan.points))


if __name__ == "__main__":
    unittest.main()
