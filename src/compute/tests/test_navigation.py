import math
import unittest
from types import SimpleNamespace

import numpy as np

from module.destination_selector import Destination, DestinationSelection
from module.map_geometry import Pose2D
from module.navigation import Navigator
from module.obstacle_map import ObstacleMap
from module.path_finder import PathPlan


class NavigatorTests(unittest.TestCase):
    def test_manual_destination_uses_the_same_pose_relative_guidance(self):
        navigator = Navigator()
        destination = Destination(1.0, 2.0)

        state = navigator.update(Pose2D(), destination=destination)

        self.assertEqual(state.destination, destination)
        self.assertAlmostEqual(state.distance_m, math.sqrt(5.0))
        self.assertAlmostEqual(state.bearing_deg, math.degrees(math.atan2(1, 2)))
        self.assertAlmostEqual(state.forward_m, 2.0)
        self.assertAlmostEqual(state.lateral_m, 1.0)

    def test_automatic_selection_enters_the_same_navigation_state(self):
        navigator = Navigator()
        destination = Destination(0.5, 1.5, clearance_m=0.2)
        selection = DestinationSelection(
            destination, candidate_count=4, tracking_ok=True,
            reason="selected known free space",
        )

        state = navigator.update(Pose2D(), selection=selection, profile="apartment")

        self.assertEqual(state.destination, destination)
        self.assertEqual(state.candidate_count, 4)
        self.assertEqual(state.profile, "apartment")

    def test_default_navigator_routes_around_known_map_hazards(self):
        states = np.zeros((40, 40), np.uint8)
        states[20:30, 20] = ObstacleMap.OBSTACLE
        obstacle_map = SimpleNamespace(
            cell_m=0.1,
            origin_x_m=-2.0,
            origin_z_m=-2.0,
            state_grid=lambda: states,
        )
        navigator = Navigator()
        destination = Destination(0.0, 1.5)

        state = navigator.update(
            Pose2D(), obstacle_map, destination=destination,
        )

        self.assertTrue(state.path.valid)
        self.assertEqual(state.path.reason, "local path")
        self.assertGreater(len(state.path.points), 2)

    def test_navigator_delegates_path_creation_to_the_injected_path_finder(self):
        class RecordingPathFinder:
            def __init__(self):
                self.calls = []

            def find_path(self, obstacle_map, pose, destination, *, profile):
                self.calls.append((obstacle_map, pose, destination, profile))
                return PathPlan(
                    destination, ((pose.x_m, pose.z_m),
                                  (destination.x_m, destination.z_m)),
                    True, "custom path",
                )

        path_finder = RecordingPathFinder()
        navigator = Navigator(path_finder=path_finder)
        destination = Destination(1.0, 2.0)
        marker = object()

        state = navigator.update(
            Pose2D(), marker, destination=destination, profile="custom"
        )

        self.assertEqual(state.reason, "custom path")
        self.assertEqual(state.path.reason, "custom path")
        self.assertEqual(path_finder.calls[0][0], marker)
        self.assertEqual(path_finder.calls[0][3], "custom")

    def test_clear_ahead_clears_an_active_destination(self):
        navigator = Navigator()
        navigator.set_destination(Destination(1.0, 2.0))
        clear = DestinationSelection(
            None, candidate_count=0, tracking_ok=True,
            reason="clear ahead", clear_ahead=True,
        )

        state = navigator.update(Pose2D(), selection=clear)

        self.assertIsNone(state.destination)
        self.assertTrue(state.clear_ahead)


if __name__ == "__main__":
    unittest.main()
