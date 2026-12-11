import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from compute.module.destination_selector import Destination
from compute.module.map_geometry import Pose2D
from compute.module.map_view import render_best_guess_navigator
from compute.module.navigation import NavigationState
from compute.module.obstacle_map import ObstacleMap
from compute.module.path_finder import PathPlan
from interface.contracts import HandInputState, TactileState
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

    @staticmethod
    def _snapshot():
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
            walked_path_mask=lambda: np.zeros_like(states, dtype=bool),
        )
        return SimpleNamespace(
            timestamp_s=0.0,
            pose=Pose2D(),
            obstacle_map=obstacle_map,
        )

    def test_joystick_cycles_between_automatic_and_clicked_modes_once_per_push(self):
        lens = self._lens()
        snapshot = self._snapshot()

        automatic = lens.update(snapshot, HandInputState(timestamp_s=0.0))
        self.assertEqual(automatic.view_payload.destination_mode, "best_guess")

        clicked_mode = lens.update(
            snapshot, HandInputState(joystick=1.0, timestamp_s=1.0)
        )
        self.assertEqual(clicked_mode.view_payload.destination_mode, "click")
        held = lens.update(
            snapshot, HandInputState(joystick=1.0, timestamp_s=1.1)
        )
        self.assertEqual(held.view_payload.destination_mode, "click")

        lens.update(snapshot, HandInputState(timestamp_s=1.2))
        automatic_again = lens.update(
            snapshot, HandInputState(joystick=-1.0, timestamp_s=2.0)
        )
        self.assertEqual(automatic_again.view_payload.destination_mode, "best_guess")

    def test_click_sets_a_world_space_destination_and_selects_click_mode(self):
        lens = self._lens()
        snapshot = self._snapshot()

        lens.handle_view_click(snapshot, 0.75, 0.25)
        output = lens.update(snapshot, HandInputState(timestamp_s=1.0))

        self.assertEqual(output.view_payload.destination_mode, "click")
        self.assertAlmostEqual(output.view_payload.destination.x_m, 1.05)
        self.assertAlmostEqual(output.view_payload.destination.z_m, 0.95)

    def test_wasd_moves_manual_destination_by_map_cells(self):
        lens = self._lens()
        snapshot = self._snapshot()

        lens.handle_view_click(snapshot, 0.5, 0.5)
        start = lens._clicked_destination
        lens.handle_view_key(snapshot, "d")
        lens.handle_view_key(snapshot, "w")

        self.assertEqual(lens._destination_mode, "click")
        self.assertAlmostEqual(lens._clicked_destination.x_m, start.x_m + 0.1)
        self.assertAlmostEqual(lens._clicked_destination.z_m, start.z_m + 0.1)

    def test_scaled_display_maps_clicks_farther_from_the_user(self):
        lens = self._lens()
        snapshot = self._snapshot()
        snapshot.obstacle_map.settings["display_grid_scale"] = 2.0

        lens.handle_view_click(snapshot, 0.70, 0.50)

        self.assertAlmostEqual(lens._clicked_destination.x_m, 1.65)
        self.assertAlmostEqual(lens._clicked_destination.z_m, -0.05)

    def test_display_scale_one_is_unchanged_and_larger_scale_changes_render(self):
        snapshot = self._snapshot()
        selection = SimpleNamespace(destination=None, clear_ahead=False)
        default_image = render_best_guess_navigator(
            snapshot.obstacle_map, selection
        )
        snapshot.obstacle_map.settings["display_grid_scale"] = 1.0
        scale_one_image = render_best_guess_navigator(
            snapshot.obstacle_map, selection
        )
        snapshot.obstacle_map.settings["display_grid_scale"] = 2.0
        zoomed_out_image = render_best_guess_navigator(
            snapshot.obstacle_map, selection
        )

        np.testing.assert_array_equal(default_image, scale_one_image)
        self.assertGreater(np.count_nonzero(default_image != zoomed_out_image), 0)
        np.testing.assert_array_equal(zoomed_out_image[0, 0], (50, 50, 50))

    def test_tracking_loss_with_retained_destination_is_rendered_as_status(self):
        lens = self._lens()
        snapshot = self._snapshot()
        navigation = NavigationState(
            destination=Destination(0.0, 1.0),
            distance_m=None,
            bearing_deg=None,
            forward_m=None,
            lateral_m=None,
            clear_ahead=False,
            tracking_ok=False,
            reason="tracking unavailable",
        )

        with patch.object(lens._navigator, "update", return_value=navigation):
            output = lens.update(snapshot, HandInputState(timestamp_s=1.0))

        self.assertEqual(output.header_text, "Best guess: tracking unavailable")
        self.assertIn("Tracking unavailable.", output.info_lines)


if __name__ == "__main__":
    unittest.main()
