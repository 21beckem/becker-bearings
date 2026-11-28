"""Screen-only first step of the best-guess navigation lens."""

from compute.module.best_guess_navigator import AdaptiveNavigator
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
        self._previous_target = None
        self._adaptive = AdaptiveNavigator()

    def start(self, context):
        self.context = context
        self._previous_target = None
        self._adaptive.reset()

    def update(self, snapshot, input_state):
        if snapshot is None:
            return LensOutput(
                tactile=TactileFrame.off(),
                header_text="Best-Guess Navigator waiting for map data",
                info_title=self.manifest.name,
                info_lines=("Waiting for a tracked obstacle map.",),
                view_mode="best_guess_navigator",
            )

        selection, profile = self._adaptive.update(
            snapshot.obstacle_map,
            pose=snapshot.pose,
            previous_target=self._previous_target,
            timestamp_s=snapshot.timestamp_s,
        )
        if selection.clear_ahead:
            self._previous_target = None
            header = "All clear: keep walking"
            lines = (
                "No known obstacle is in the forward view.",
                "Keep walking straight.",
            )
        elif selection.target is None:
            self._previous_target = None
            header = "Best guess: no destination"
            lines = (
                selection.reason.capitalize() + ".",
                "The selector uses known free floor only.",
            )
        else:
            target = selection.target
            self._previous_target = (target.x_m, target.z_m)
            side = (
                "left" if target.bearing_deg < -1 else
                "right" if target.bearing_deg > 1 else "ahead"
            )
            header = (
                f"Best guess: {abs(target.bearing_deg):.0f}° {side}, "
                f"{target.distance_m:.1f} m"
            )
            lines = (
                f"Target: {target.x_m:.2f} m X, {target.z_m:.2f} m Z.",
                f"Direction: {target.bearing_deg:+.1f}°; forward distance "
                f"{target.forward_m:.2f} m.",
                f"Known-floor clearance: {target.clearance_m:.2f} m; "
                f"{selection.candidate_count} reachable candidates.",
                f"Automatic profile: {profile}.",
                "Destination selection only; path and grip output are not implemented.",
            )

        return LensOutput(
            tactile=TactileFrame.off(),
            header_text=header,
            info_title=self.manifest.name,
            info_lines=lines,
            view_mode="best_guess_navigator",
            view_payload=selection,
        )

    def destroy(self):
        self.context = None
        self._previous_target = None
        self._adaptive.reset()
