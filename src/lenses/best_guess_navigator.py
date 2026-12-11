"""Screen-only first step of the best-guess navigation lens."""

from compute.module.destination_selector import AdaptiveDestinationSelector, Destination
from compute.module.map_view import display_grid_scale
from compute.module.navigation import Navigator
from interface.contracts import (
    Lens, LensManifest, LensOutput, SettingSpec, TactileFrame, TactileState,
)


class BestGuessNavigatorLens(Lens):
    manifest = LensManifest(
        lens_id="best_guess_navigator",
        name="Best-Guess Navigator",
        description=(
            "Chooses a stable, forward-biased destination from known open floor."
        ),
        settings=(
            SettingSpec(
                key="flip_directions",
                label="Flip directions",
                value_type="bool",
                default=False,
                description=(
                    "Reverse left and right in the tactile direction mapping."
                ),
                label_audio_key="settings.label.flip_directions",
            ),
        ),
        grip_rotation=90
    )

    _STRAIGHT_BEARING_DEG = 15.0
    _FAR_BEARING_DEG = 30.0
    _TURN_BEARING_DEG = 60.0
    _TURN_RIGHT_POINTS = (0, 5, 10)
    _TURN_LEFT_POINTS = (4, 9, 14)
    _MODE_BEST_GUESS = "best_guess"
    _MODE_CLICK = "click"
    _DESTINATION_KEY_DIRECTIONS = {
        "w": (0, 1),
        "a": (-1, 0),
        "s": (0, -1),
        "d": (1, 0),
    }

    def __init__(self):
        self._selector = AdaptiveDestinationSelector()
        self._navigator = Navigator()
        self._destination_mode = self._MODE_BEST_GUESS
        self._clicked_destination = None
        self._last_joystick_direction = 0

    def start(self, context):
        self.context = context
        self._selector.reset()
        self._navigator.reset()
        self._destination_mode = self._MODE_BEST_GUESS
        self._clicked_destination = None
        self._last_joystick_direction = 0

    def update(self, snapshot, input_state):
        if snapshot is None:
            return LensOutput(
                tactile=self._status_tactile(),
                header_text="Best-Guess Navigator waiting for map data",
                info_title=self.manifest.name,
                info_lines=("Waiting for a tracked obstacle map.",),
                view_mode="best_guess_navigator",
            )

        self._update_destination_mode(input_state)
        if self._destination_mode == self._MODE_CLICK:
            profile = "apartment"
            if self._clicked_destination is None:
                self._navigator.clear_destination()
                navigation = self._navigator.update(
                    snapshot.pose,
                    snapshot.obstacle_map,
                    reason="no clicked destination",
                    tracking_ok=getattr(snapshot.obstacle_map, "tracking_ok", False),
                    profile=profile,
                    destination_mode=self._MODE_CLICK,
                )
            else:
                navigation = self._navigator.update(
                    snapshot.pose,
                    snapshot.obstacle_map,
                    destination=self._clicked_destination,
                    reason="clicked destination",
                    tracking_ok=getattr(snapshot.obstacle_map, "tracking_ok", False),
                    profile=profile,
                    destination_mode=self._MODE_CLICK,
                )
        else:
            selection, profile = self._selector.update(
                snapshot.obstacle_map,
                pose=snapshot.pose,
                timestamp_s=snapshot.timestamp_s,
            )
            navigation = self._navigator.update(
                snapshot.pose,
                snapshot.obstacle_map,
                selection=selection,
                profile=profile,
                destination_mode=self._MODE_BEST_GUESS,
            )
        values = (
            self.context.settings.values(self.manifest.lens_id)
            if self.context is not None and self.context.settings is not None
            else {}
        )
        flip_directions = bool(values.get("flip_directions", False))
        mode_label = ("Clicked destination" if self._destination_mode == self._MODE_CLICK
                      else "Best guess")
        if navigation.clear_ahead:
            header = "All clear: keep walking"
            lines = (
                "No known obstacle is in the forward view.",
                "Keep walking straight.",
            )
        elif navigation.destination is not None and navigation.bearing_deg is None:
            header = f"{mode_label}: tracking unavailable"
            lines = (
                navigation.reason.capitalize() + ".",
                "The destination is retained until tracking returns.",
            )
        elif (navigation.destination is not None and navigation.path is not None
              and not navigation.path.valid):
            header = f"{mode_label}: no path"
            lines = (
                navigation.reason.capitalize() + ".",
                "The selected destination is retained while the path finder "
                "looks for a usable route.",
            )
        elif navigation.destination is None:
            header = f"{mode_label}: no destination"
            lines = (
                navigation.reason.capitalize() + ".",
                "Use WASD or click the map to choose a destination." if self._destination_mode == self._MODE_CLICK
                else "The selector uses known free floor only.",
            )
        else:
            destination = navigation.destination
            side = (
                "left" if navigation.bearing_deg < -1 else
                "right" if navigation.bearing_deg > 1 else "ahead"
            )
            header = (
                f"{mode_label}: {abs(navigation.bearing_deg):.0f}° {side}, "
                f"{navigation.distance_m:.1f} m"
            )
            lines = (
                f"Destination: {destination.x_m:.2f} m X, "
                f"{destination.z_m:.2f} m Z.",
                f"Direction: {navigation.bearing_deg:+.1f}°; forward distance "
                f"{navigation.forward_m:.2f} m.",
                f"Known-floor clearance: {destination.clearance_m:.2f} m; "
                f"{navigation.candidate_count} reachable candidates.",
                f"Automatic profile: {profile}.",
                "Destination mode: clicked grid point." if self._destination_mode == self._MODE_CLICK
                else "Destination mode: automatic best guess.",
                "Grip direction mapping: flipped." if flip_directions else
                "Grip direction mapping: normal.",
            )

        return LensOutput(
            tactile=self._tactile_for_navigation(navigation, flip_directions),
            header_text=header,
            info_title=self.manifest.name,
            info_lines=lines,
            view_mode="best_guess_navigator",
            view_payload=navigation,
        )

    def _update_destination_mode(self, input_state):
        joystick = 0.0 if input_state is None else float(
            getattr(input_state, "joystick", 0.0)
        )
        direction = 1 if joystick > 0.5 else -1 if joystick < -0.5 else 0
        if direction == 0:
            self._last_joystick_direction = 0
            return
        if direction == self._last_joystick_direction:
            return
        modes = (self._MODE_BEST_GUESS, self._MODE_CLICK)
        index = modes.index(self._destination_mode)
        self._destination_mode = modes[(index + direction) % len(modes)]
        self._last_joystick_direction = direction

    def handle_view_click(self, snapshot, x_fraction, y_fraction):
        """Set a persistent world-space destination from a map-view click."""
        if snapshot is None or snapshot.obstacle_map is None:
            return
        grid = snapshot.obstacle_map
        try:
            x_fraction = float(x_fraction)
            y_fraction = float(y_fraction)
        except (TypeError, ValueError):
            return
        if not 0.0 <= x_fraction <= 1.0 or not 0.0 <= y_fraction <= 1.0:
            return
        scale = display_grid_scale(grid)
        if scale == 1.0 or getattr(grid, "pose", None) is None:
            col = int(x_fraction * grid.side)
            row_from_top = int(y_fraction * grid.side)
        else:
            pose = grid.pose
            pose_col = (pose.x_m - grid.origin_x_m) / grid.cell_m
            pose_row = grid.side - (pose.z_m - grid.origin_z_m) / grid.cell_m
            screen_col = x_fraction * grid.side
            screen_row = y_fraction * grid.side
            col = pose_col + (screen_col - pose_col) * scale
            row_from_top = pose_row + (screen_row - pose_row) * scale
        row = grid.side - 1 - row_from_top
        self._clicked_destination = Destination(
            grid.origin_x_m + (col + 0.5) * grid.cell_m,
            grid.origin_z_m + (row + 0.5) * grid.cell_m,
        )
        self._destination_mode = self._MODE_CLICK

    def handle_view_key(self, snapshot, key):
        """Move the manual destination by one map cell with WASD."""
        if snapshot is None or getattr(snapshot, "obstacle_map", None) is None:
            return
        direction = self._DESTINATION_KEY_DIRECTIONS.get(str(key).lower())
        if direction is None:
            return
        grid = snapshot.obstacle_map
        destination = self._clicked_destination or self._navigator.destination
        if destination is None:
            pose = getattr(grid, "pose", None) or getattr(snapshot, "pose", None)
            if pose is None:
                return
            x_m, z_m = float(pose.x_m), float(pose.z_m)
        else:
            x_m, z_m = destination.x_m, destination.z_m
        dx, dz = direction
        step = float(grid.cell_m)
        x_m += dx * step
        z_m += dz * step
        minimum_x = float(grid.origin_x_m) + step / 2.0
        maximum_x = float(grid.origin_x_m) + (int(grid.side) - 0.5) * step
        minimum_z = float(grid.origin_z_m) + step / 2.0
        maximum_z = float(grid.origin_z_m) + (int(grid.side) - 0.5) * step
        self._clicked_destination = Destination(
            min(maximum_x, max(minimum_x, x_m)),
            min(maximum_z, max(minimum_z, z_m)),
        )
        self._destination_mode = self._MODE_CLICK

    def _status_tactile(self):
        points = [TactileState.OFF] * 20
        points[2] = TactileState.HIGH
        return TactileFrame(tuple(points))

    @classmethod
    def _tactile_for_navigation(cls, navigation, flip_directions=False):
        """Encode one navigation state as the grip's directional cues."""
        points = [TactileState.OFF] * 20

        # Clear-ahead is a positive straight-ahead instruction, even though it
        # has no destination object. It should not be confused with an error.
        if getattr(navigation, "clear_ahead", False):
            points[17] = TactileState.HIGH
            return TactileFrame(tuple(points))

        destination = getattr(navigation, "destination", None)
        path = getattr(navigation, "path", None)
        if (destination is None or path is None or not path.valid or
                getattr(navigation, "bearing_deg", None) is None):
            points[2] = TactileState.HIGH
            return TactileFrame(tuple(points))

        bearing_deg = float(navigation.bearing_deg)
        if flip_directions:
            bearing_deg = -bearing_deg

        if bearing_deg >= cls._TURN_BEARING_DEG:
            direction_points = (15, *cls._TURN_RIGHT_POINTS)
        elif bearing_deg <= -cls._TURN_BEARING_DEG:
            direction_points = (19, *cls._TURN_LEFT_POINTS)
        elif bearing_deg >= cls._FAR_BEARING_DEG:
            direction_points = (15,)
        elif bearing_deg <= -cls._FAR_BEARING_DEG:
            direction_points = (19,)
        elif bearing_deg >= cls._STRAIGHT_BEARING_DEG:
            direction_points = (16,)
        elif bearing_deg <= -cls._STRAIGHT_BEARING_DEG:
            direction_points = (18,)
        else:
            direction_points = (17,)

        for point in direction_points:
            points[point] = TactileState.HIGH
        return TactileFrame(tuple(points))

    def destroy(self):
        self.context = None
        self._selector.reset()
        self._navigator.reset()
        self._clicked_destination = None
        self._last_joystick_direction = 0
