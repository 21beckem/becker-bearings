"""Screen-only first step of the best-guess navigation lens."""

from compute.module.best_guess_navigator import (
    DESTINATION_PROFILES, select_best_guess_destination,
)
from interface.contracts import (
    Lens, LensManifest, LensOutput, SettingSpec, TactileFrame,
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
                key="destination_profile",
                label="Destination profile",
                value_type="choice",
                default="apartment",
                choices=("apartment", "open_space", "custom"),
                choice_labels=("Apartment", "Open space (original)", "Custom"),
                description=(
                    "Apartment accepts smaller green floor areas and can use a "
                    "green target beyond unmeasured cells. Open space preserves "
                    "the original stricter selector. Custom uses the tuning "
                    "options below."
                ),
                label_audio_key="settings.label.destination_profile",
            ),
            SettingSpec(
                key="minimum_target_distance_m",
                label="Minimum target distance",
                value_type="float",
                default=0.45,
                description=(
                    "Closest distance at which a green area can become a "
                    "destination in Custom mode."
                ),
                minimum=0.4,
                maximum=1.5,
                step=0.05,
                label_audio_key="settings.label.minimum_target_distance_m",
            ),
            SettingSpec(
                key="minimum_clearance_m",
                label="Minimum destination clearance",
                value_type="float",
                default=0.05,
                description=(
                    "Minimum measured free-space clearance around a destination "
                    "cell in Custom mode."
                ),
                minimum=0.05,
                maximum=0.5,
                step=0.05,
                label_audio_key="settings.label.minimum_clearance_m",
            ),
            SettingSpec(
                key="preferred_clearance_m",
                label="Preferred destination clearance",
                value_type="float",
                default=0.30,
                description=(
                    "Clearance that gives a destination the full open-space "
                    "score in Custom mode."
                ),
                minimum=0.10,
                maximum=1.5,
                step=0.05,
                label_audio_key="settings.label.preferred_clearance_m",
            ),
            SettingSpec(
                key="open_space_radius_m",
                label="Open-area sample radius",
                value_type="float",
                default=0.20,
                description=(
                    "Radius used to measure how much known free floor surrounds "
                    "a destination in Custom mode."
                ),
                minimum=0.10,
                maximum=1.0,
                step=0.05,
                label_audio_key="settings.label.open_space_radius_m",
            ),
            SettingSpec(
                key="allow_unknown_approach",
                label="Allow unknown approach",
                value_type="bool",
                default=True,
                description=(
                    "Allow plain unknown cells between the camera and a known "
                    "green destination in Custom mode; known hazards still "
                    "block it."
                ),
                label_audio_key="settings.label.allow_unknown_approach",
            ),
        ),
    )

    def __init__(self):
        self._previous_target = None

    def start(self, context):
        self.context = context
        self._previous_target = None

    @staticmethod
    def validate_settings(values):
        minimum = float(values.get("minimum_clearance_m", 0.05))
        preferred = float(values.get("preferred_clearance_m", 0.30))
        if preferred < minimum:
            return "Preferred destination clearance cannot be below the minimum."
        return None

    def update(self, snapshot, input_state):
        if snapshot is None:
            return LensOutput(
                tactile=TactileFrame.off(),
                header_text="Best-Guess Navigator waiting for map data",
                info_title=self.manifest.name,
                info_lines=("Waiting for a tracked obstacle map.",),
                view_mode="best_guess_navigator",
            )

        selection = select_best_guess_destination(
            snapshot.obstacle_map,
            pose=snapshot.pose,
            previous_target=self._previous_target,
            **self._selection_options(),
        )
        if selection.target is None:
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
                f"Profile: {self._profile()}.",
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

    def _profile(self):
        values = self.context.settings.values(self.manifest.lens_id)
        profile = values.get("destination_profile", "apartment")
        return profile if profile in (*DESTINATION_PROFILES, "custom") else "apartment"

    def _selection_options(self):
        profile = self._profile()
        if profile != "custom":
            return {"profile": profile}
        values = self.context.settings.values(self.manifest.lens_id)
        return {
            "profile": "apartment",
            "min_distance_m": float(values.get("minimum_target_distance_m", 0.45)),
            "min_clearance_m": float(values.get("minimum_clearance_m", 0.05)),
            "preferred_clearance_m": float(
                values.get("preferred_clearance_m", 0.30)
            ),
            "open_space_radius_m": float(
                values.get("open_space_radius_m", 0.20)
            ),
            "allow_unknown_path": bool(
                values.get("allow_unknown_approach", True)
            ),
        }
