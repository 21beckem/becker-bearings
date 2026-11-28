"""Four-sector distance lens for the tactile grip."""

from bisect import bisect_right

from compute.module.finger_rays import analyze_finger_sectors
from interface.contracts import (
    Lens, LensManifest, LensOutput, SettingSpec, TactileFrame, TactileState,
)


class FingerRaysLens(Lens):
    manifest = LensManifest(
        lens_id="finger_rays",
        name="Finger Rays",
        description=(
            "Splits the visible field into symmetric inner and outer sectors "
            "and encodes the nearest object distance on each finger."
        ),
        settings=(
            SettingSpec(
                key="reverse_distance_mapping",
                label="Reverse distance mapping",
                value_type="bool",
                default=False,
                description="Put close objects at the fingertip and far objects at the base.",
                label_audio_key="settings.label.reverse_distance_mapping",
            ),
            SettingSpec(
                key="include_palm",
                label="Include palm",
                value_type="bool",
                default=False,
                description="Use the two palm points for five distance levels instead of three.",
                label_audio_key="settings.label.include_palm",
            ),
            SettingSpec(
                key="ray_length_m",
                label="Field distance",
                value_type="float",
                default=3.0,
                description="Maximum distance represented by each sector.",
                minimum=0.5,
                maximum=3.0,
                label_audio_key="settings.label.ray_length_m",
            ),
            SettingSpec(
                key="inner_slice_width_percent",
                label="Inner slice width",
                value_type="float",
                default=25.0,
                description=(
                    "Width of each inner slice as a percentage of the camera field of view. "
                    "The two inner slices are always equal."
                ),
                minimum=5.0,
                maximum=50.0,
                step=5.0,
                label_audio_key="settings.label.inner_slice_width_percent",
            ),
            SettingSpec(
                key="outer_slice_width_percent",
                label="Outer slice width",
                value_type="float",
                default=25.0,
                description=(
                    "Width of each outer slice as a percentage of the camera field of view. "
                    "The two outer slices are always equal."
                ),
                minimum=5.0,
                maximum=50.0,
                step=5.0,
                label_audio_key="settings.label.outer_slice_width_percent",
            ),
            SettingSpec(
                key="distance_gap_growth",
                label="Distance gap growth",
                value_type="float",
                default=1.0,
                description=(
                    "Multiplier for each successive distance band. One is evenly spaced; "
                    "larger values make farther bands wider."
                ),
                minimum=1.0,
                maximum=3.0,
                step=0.25,
                label_audio_key="settings.label.distance_gap_growth",
            ),
        ),
    )

    _FINGER_BASES = (0, 5, 10, 15)

    def __init__(self):
        self.context = None

    def start(self, context):
        self.context = context

    @staticmethod
    def validate_settings(values):
        inner = float(values.get("inner_slice_width_percent", 25.0))
        outer = float(values.get("outer_slice_width_percent", 25.0))
        if 2.0 * (inner + outer) > 100.0:
            return (
                "The inner and outer slice widths together cannot exceed "
                "the camera field of view."
            )
        return None

    def update(self, snapshot, input_state):
        values = self.context.settings.values(self.manifest.lens_id)
        include_palm = bool(values.get("include_palm", False))
        reverse = bool(values.get("reverse_distance_mapping", False))
        slot_count = 5 if include_palm else 3
        ray_length_m = float(values.get("ray_length_m", 3.0))
        inner_width_percent = float(
            values.get("inner_slice_width_percent", 25.0)
        )
        outer_width_percent = float(
            values.get("outer_slice_width_percent", 25.0)
        )
        distance_gap_growth = float(values.get("distance_gap_growth", 1.0))

        points = [TactileState.OFF] * 20
        if snapshot is None:
            return LensOutput(
                tactile=TactileFrame(tuple(points)),
                header_text="Finger Rays waiting for depth data",
                info_title=self.manifest.name,
                info_lines=("Waiting for a processed stereo frame.",),
                view_mode="finger_rays",
            )

        analysis = analyze_finger_sectors(
            snapshot.result,
            snapshot.obstacle_map,
            ray_length_m,
            slot_count=slot_count,
            inner_width_percent=inner_width_percent,
            outer_width_percent=outer_width_percent,
            distance_gap_growth=distance_gap_growth,
        )
        sector_lines = []
        detected = 0
        for sector in analysis.sectors:
            distance = sector.nearest_distance_m
            if distance is None:
                sector_lines.append(f"Sector {sector.index + 1}: no object detected")
                continue
            detected += 1
            slot = self._point_offset(distance, analysis, reverse)
            points[self._FINGER_BASES[sector.index] + slot] = TactileState.HIGH
            sector_lines.append(
                f"Sector {sector.index + 1}: {distance:.2f} m "
                f"({sector.source}, point {self._FINGER_BASES[sector.index] + slot:02d})"
            )

        direction = "reversed" if reverse else "tip=far / base=close"
        level_text = "5 distance levels including palm" if include_palm else "3 finger distance levels"
        header = f"Finger Rays: {detected}/4 sectors detected"
        return LensOutput(
            tactile=TactileFrame(tuple(points)),
            header_text=header,
            info_title=self.manifest.name,
            info_lines=(
                f"FOV: {analysis.hfov_deg:.1f}°; inner slices "
                f"{analysis.inner_width_deg:.1f}°, outer slices "
                f"{analysis.outer_width_deg:.1f}°.",
                f"Range: {analysis.min_range_m:.2f}–{analysis.max_range_m:.2f} m; {level_text}.",
                f"Distance gap growth: {analysis.distance_gap_growth:g}×.",
                f"Mapping: {direction}.",
                *sector_lines,
            ),
            view_mode="finger_rays",
            view_payload=analysis,
        )

    @staticmethod
    def _point_offset(distance_m, analysis, reverse):
        boundaries = analysis.distance_boundaries_m
        if not boundaries:
            span = analysis.max_range_m - analysis.min_range_m
            boundaries = tuple(
                analysis.min_range_m + span * index / analysis.slot_count
                for index in range(1, analysis.slot_count)
            )
        band_from_close = bisect_right(
            boundaries, float(distance_m)
        )
        band_from_close = min(analysis.slot_count - 1, max(0, band_from_close))
        if reverse:
            return band_from_close
        return analysis.slot_count - 1 - band_from_close

    def destroy(self):
        self.context = None
