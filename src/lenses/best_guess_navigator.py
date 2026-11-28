"""Screen-only first step of the best-guess navigation lens."""

from compute.module.destination_selector import AdaptiveDestinationSelector
from compute.module.navigation import Navigator
from interface.contracts import Lens, LensManifest, LensOutput, TactileFrame


class BestGuessNavigatorLens(Lens):
    manifest = LensManifest(
        lens_id="best_guess_navigator",
        name="Best-Guess Navigator",
        description=(
            "Chooses a stable, forward-biased destination from known open floor."
        ),
    )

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
                tactile=TactileFrame.off(),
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
                "Path and grip output are not implemented.",
            )

        return LensOutput(
            tactile=TactileFrame.off(),
            header_text=header,
            info_title=self.manifest.name,
            info_lines=lines,
            view_mode="best_guess_navigator",
            view_payload=navigation,
        )

    def destroy(self):
        self.context = None
        self._selector.reset()
        self._navigator.reset()
