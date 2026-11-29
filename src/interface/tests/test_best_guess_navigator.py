import unittest
from types import SimpleNamespace

import numpy as np

from compute.module.destination_selector import Destination
from compute.module.map_geometry import Pose2D
from compute.module.navigation import NavigationState
from compute.module.obstacle_map import ObstacleMap
from compute.module.path_finder import PathPlan
from interface.contracts import TactileState
from lenses.best_guess_navigator import BestGuessNavigatorLens


class BestGuessNavigatorLensTests(unittest.TestCase):
    def _lens(self):
        lens = BestGuessNavigatorLens()
        lens.start(None)
        return lens

    def test_lens_has_no_manual_settings(self):
        lens = self._lens()
        self.assertEqual(
            [spec.key for spec in lens.manifest.settings],
            ["flip_directions"],
        )

    @staticmethod
    def _navigation(bearing_deg, *, clear_ahead=False, valid=True,
                    destination=True):
        target = Destination(0.0, 1.0) if destination else None
        return NavigationState(
            destination=target,
            distance_m=1.0 if destination else None,
            bearing_deg=bearing_deg if destination else None,
            forward_m=1.0 if destination else None,
            lateral_m=0.0 if destination else None,
            clear_ahead=clear_ahead,
            tracking_ok=True,
            reason="local path" if valid else "no local path",
            path=(
                PathPlan(target, ((0.0, 0.0), (0.0, 1.0)), valid,
                         "local path" if valid else "no local path")
                if destination else None
            ),
        )

    def test_direction_column_maps_bearing_to_grip_points(self):
        lens = self._lens()
        cases = (
            (60.0, (0, 5, 10, 15)),
            (40.0, (15,)),
            (20.0, (16,)),
            (0.0, (17,)),
            (-20.0, (18,)),
            (-40.0, (19,)),
            (-60.0, (4, 9, 14, 19)),
        )
        for bearing, expected in cases:
            with self.subTest(bearing=bearing):
                tactile = lens._tactile_for_navigation(
                    self._navigation(bearing)
                )
                active = tuple(
                    index for index, point in enumerate(tactile.points)
                    if point == TactileState.HIGH
                )
                self.assertEqual(active, expected)

    def test_missing_route_uses_status_point(self):
        lens = self._lens()
        for navigation in (
            self._navigation(0.0, valid=False),
            self._navigation(None, destination=False),
        ):
            with self.subTest(navigation=navigation):
                tactile = lens._tactile_for_navigation(navigation)
                active = tuple(
                    index for index, point in enumerate(tactile.points)
                    if point == TactileState.HIGH
                )
                self.assertEqual(active, (2,))

    def test_clear_ahead_uses_straight_point(self):
        tactile = BestGuessNavigatorLens._tactile_for_navigation(
            self._navigation(None, clear_ahead=True, destination=False)
        )
        active = tuple(
            index for index, point in enumerate(tactile.points)
            if point == TactileState.HIGH
        )
        self.assertEqual(active, (17,))

    def test_flip_directions_reverses_direction_column_and_turn_points(self):
        lens = self._lens()
        for bearing, expected in ((20.0, (18,)), (60.0, (4, 9, 14, 19))):
            with self.subTest(bearing=bearing):
                tactile = lens._tactile_for_navigation(
                    self._navigation(bearing), flip_directions=True
                )
                active = tuple(
                    index for index, point in enumerate(tactile.points)
                    if point == TactileState.HIGH
                )
                self.assertEqual(active, expected)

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
