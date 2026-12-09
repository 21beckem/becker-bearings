"""Semantic object labels projected into the tracked top-down map."""

from compute.module.recognition import GeminiRecognitionService
from interface.contracts import (
    Lens, LensManifest, LensOutput, SettingSpec, TactileFrame,
)


class RecognitionLens(Lens):
    manifest = LensManifest(
        lens_id="recognition",
        name="Recognition",
        description=(
            "Pairs Gemini image boxes with matching CREStereo depth to place "
            "object labels in the tracked 2D map."
        ),
        settings=(
            SettingSpec(
                key="model",
                label="Gemini model",
                value_type="string",
                default="gemini-4-live",
                description="Live model used for recognition.",
                choices=("gemini-4-live", "gemini-3.8-live"),
                choice_labels=("Gemini 4 Live", "Gemini 3.8 Live"),
            ),
            SettingSpec(
                key="analysis_interval_s",
                label="Analysis interval",
                value_type="float",
                default=1.0,
                description=(
                    "Seconds between cloud recognition frames. The Live API "
                    "accepts at most one image per second."
                ),
                choices=(1.0, 2.0, 5.0, 10.0),
                choice_labels=("1 second", "2 seconds", "5 seconds", "10 seconds"),
            ),
        ),
    )

    def __init__(self):
        self.context = None
        self._service = None
        self._configuration = None

    def start(self, context):
        self.context = context
        self._ensure_service()

    def _settings(self):
        if self.context is None or self.context.settings is None:
            return {}
        return self.context.settings.values(self.manifest.lens_id)

    def _ensure_service(self):
        values = self._settings()
        configuration = (
            str(values.get("model", "gemini-4-live")),
            max(1.0, float(values.get("analysis_interval_s", 1.0))),
        )
        if configuration == self._configuration and self._service is not None:
            return
        if self._service is not None:
            self._service.close()
        self._configuration = configuration
        self._service = GeminiRecognitionService(
            model=configuration[0], interval_s=configuration[1]
        )
        self._service.start()

    def update(self, snapshot, input_state):
        self._ensure_service()
        if snapshot is not None:
            self._service.submit(getattr(snapshot, "crestereo_input", None))
            self._service.submit_depth(
                getattr(snapshot, "crestereo_output", None)
            )
        result = self._service.latest()

        if snapshot is None:
            header = "Recognition waiting for camera data"
            lines = ("Waiting for a processed stereo frame.",)
        elif result.status == "disabled":
            header = "Recognition needs an API key"
            lines = (
                "Add GEMINI_API_KEY to the git-ignored .env.local file.",
                "Local depth and obstacle mapping continue without cloud recognition.",
            )
        elif result.status == "error":
            header = "Recognition unavailable"
            lines = (
                result.error or "The Gemini Live connection failed.",
                f"Frames sent: {result.sent_frames}; results: "
                f"{result.received_frames}.",
                "The local obstacle map is still active.",
            )
        elif getattr(snapshot, "crestereo_input", None) is None:
            header = "Recognition waiting for CREStereo"
            lines = (
                "Waiting for the first CREStereo frame.",
                "Only frames processed by CREStereo are sent to Gemini.",
            )
        elif result.status == "waiting_depth":
            header = "Recognition waiting for CREStereo depth"
            lines = (
                "Gemini returned boxes; waiting for matching disparity.",
                f"Frames sent: {result.sent_frames}; results: "
                f"{result.received_frames}.",
            )
        elif result.status in ("waiting", "queued"):
            header = "Recognition analyzing CREStereo frame"
            lines = (
                "Waiting for the first Gemini result.",
                f"Frames sent: {result.sent_frames}; results: "
                f"{result.received_frames}.",
            )
        else:
            count = len(result.labels)
            header = f"Recognition: {count} mapped object{'s' if count != 1 else ''}"
            object_lines = tuple(
                f"{label.name}: {label.distance_m:.1f} m at "
                f"({label.x_m:.2f}, {label.z_m:.2f})"
                for label in result.labels
            )
            if result.status == "unprojected":
                object_lines = (
                    f"Gemini found {len(result.detections)} object(s), but matching "
                    "CREStereo depth could not place them in the map.",
                )
            elif not object_lines:
                object_lines = ("No supported objects detected in the latest frame.",)
            lines = (
                f"Model: {self._configuration[0]}; interval: "
                f"{self._configuration[1]:g} s.",
                f"Frames sent: {result.sent_frames}; results: "
                f"{result.received_frames}; latest latency: "
                f"{result.latency_ms:.0f} ms."
                if result.latency_ms is not None else
                f"Frames sent: {result.sent_frames}; results: "
                f"{result.received_frames}.",
                *object_lines,
            )

        return LensOutput(
            tactile=TactileFrame.off(),
            header_text=header,
            info_title=self.manifest.name,
            info_lines=lines,
            view_mode="recognition",
            view_payload=result,
        )

    def destroy(self):
        if self._service is not None:
            self._service.close()
        self._service = None
        self._configuration = None
        self.context = None

