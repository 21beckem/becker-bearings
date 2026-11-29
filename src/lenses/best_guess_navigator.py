"""Screen-only first step of the best-guess navigation lens."""

from compute.module.destination_selector import AdaptiveDestinationSelector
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
    )

    _STRAIGHT_BEARING_DEG = 15.0
    _FAR_BEARING_DEG = 30.0
    _TURN_BEARING_DEG = 60.0
    _TURN_RIGHT_POINTS = (0, 5, 10)
    _TURN_LEFT_POINTS = (4, 9, 14)

    def __init__(self):
        self._selector = AdaptiveDestinationSelector()
        self._navigator = Navigator()

    def start(self, context):
        self.context = context
        self._selector.reset()
        self._navigator.reset()

    def update(self, snapshot, input_state):
        if snapshot is None:
            return LensOutput(
                tactile=self._status_tactile(),
                header_text="Best-Guess Navigator waiting for map data",
                info_title=self.manifest.name,
                info_lines=("Waiting for a tracked obstacle map.",),
                view_mode="best_guess_navigator",
            )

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
        )
        values = (
            self.context.settings.values(self.manifest.lens_id)
            if self.context is not None and self.context.settings is not None
            else {}
        )
        flip_directions = bool(values.get("flip_directions", False))
        if navigation.clear_ahead:
            header = "All clear: keep walking"
            lines = (
                "No known obstacle is in the forward view.",
                "Keep walking straight.",
            )
        elif (navigation.destination is not None and navigation.path is not None
              and not navigation.path.valid):
            header = "Best guess: no path"
            lines = (
                navigation.reason.capitalize() + ".",
                "The selected destination is retained while the path finder "
                "looks for a usable route.",
            )
        elif navigation.destination is None:
            header = "Best guess: no destination"
            lines = (
                navigation.reason.capitalize() + ".",
                "The selector uses known free floor only.",
            )
        else:
            destination = navigation.destination
            side = (
                "left" if navigation.bearing_deg < -1 else
                "right" if navigation.bearing_deg > 1 else "ahead"
            )
            header = (
                f"Best guess: {abs(navigation.bearing_deg):.0f}° {side}, "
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
