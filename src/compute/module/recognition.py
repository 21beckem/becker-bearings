"""Cloud object recognition and frame-accurate map projection.

Gemini supplies semantic labels and image-space boxes.  Stereo depth and the
local pose tracker remain the authority for metric position; a model-produced
box is never treated as a world coordinate on its own.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import os
from pathlib import Path
from threading import Condition, Event, Lock, Thread
import time

import cv2
import numpy as np


OBJECT_NAMES = (
    "chair", "door", "table", "stairs-up", "stairs-down",
    "step-up", "step-down", "person", "bag",
)

LOCAL_ENV_FILENAME = ".env.local"


def parse_env_value(text, key):
    """Return one simple KEY=value entry without shell evaluation."""
    for raw_line in str(text).splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        name, separator, value = line.partition("=")
        if not separator or name.strip() != key:
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        return value or None
    return None


def gemini_api_key(local_env_path=None):
    """Read the process environment, then the git-ignored local env file."""
    configured = os.environ.get("GEMINI_API_KEY")
    if configured:
        return configured
    path = (Path(local_env_path) if local_env_path is not None else
            Path(__file__).resolve().parents[3] / LOCAL_ENV_FILENAME)
    try:
        return parse_env_value(path.read_text(encoding="utf-8-sig"),
                               "GEMINI_API_KEY")
    except OSError:
        return None


@dataclass(frozen=True)
class ImageDetection:
    name: str
    # Gemini's documented order: [ymin, xmin, ymax, xmax], normalized 0..1000.
    box_2d: tuple[int, int, int, int]


@dataclass(frozen=True)
class RecognitionResult:
    frame_id: int | None = None
    timestamp_s: float | None = None
    detections: tuple[ImageDetection, ...] = ()
    status: str = "waiting"
    error: str = ""
    sent_frames: int = 0
    received_frames: int = 0
    latency_ms: float | None = None


@dataclass(frozen=True)
class _FrameContext:
    frame_id: int
    timestamp_s: float
    jpeg: bytes
    queued_s: float


@dataclass(frozen=True)
class RecognitionObservation:
    """One Gemini result paired with the exact CREStereo frame output."""

    frame_id: int
    timestamp_s: float
    output: object
    detections: tuple[ImageDetection, ...]
    latency_ms: float


DESCRIBE_OBJECTS_FUNCTION = {
    "name": "describe_objects",
    "description": (
        "Report every clearly visible supported object in the supplied frame. "
        "Bounding boxes use [ymin, xmin, ymax, xmax], normalized from 0 to 1000."
    ),
    "behavior": "BLOCKING",
    "parameters": {
        "type": "OBJECT",
        "properties": {
            "frame_id": {
                "type": "INTEGER",
                "description": "Copy the frame_id from the request exactly.",
            },
            "objects": {
                "type": "ARRAY",
                "items": {
                    "type": "OBJECT",
                    "properties": {
                        "name": {"type": "STRING", "enum": list(OBJECT_NAMES)},
                        "box_2d": {
                            "type": "ARRAY",
                            "items": {"type": "INTEGER"},
                            "minItems": 4,
                            "maxItems": 4,
                            "description": (
                                "[ymin, xmin, ymax, xmax] normalized to 0..1000"
                            ),
                        },
                    },
                    "required": ["name", "box_2d"],
                },
            },
        },
        "required": ["frame_id", "objects"],
    },
}


def parse_detections(arguments):
    """Validate untrusted tool arguments and return a frame id plus detections."""
    if not isinstance(arguments, dict):
        raise ValueError("Recognition response was not an object")
    frame_id = int(arguments["frame_id"])
    objects = arguments.get("objects")
    if not isinstance(objects, list):
        raise ValueError("Recognition response did not contain an object list")
    detections = []
    for item in objects:
        if not isinstance(item, dict) or item.get("name") not in OBJECT_NAMES:
            continue
        box = item.get("box_2d")
        if not isinstance(box, (list, tuple)) or len(box) != 4:
            continue
        try:
            ymin, xmin, ymax, xmax = (
                int(np.clip(int(value), 0, 1000)) for value in box
            )
        except (TypeError, ValueError):
            continue
        if ymax <= ymin or xmax <= xmin:
            continue
        detections.append(ImageDetection(item["name"], (ymin, xmin, ymax, xmax)))
    return frame_id, tuple(detections)


class GeminiRecognitionService:
    """One-in-flight Gemini Live client owned by the compute runtime."""

    def __init__(self, model="gemini-4-live", interval_s=1.0,
                 request_timeout_s=15.0, api_key=None):
        self.model = str(model)
        self.interval_s = max(1.0, float(interval_s))
        self.request_timeout_s = max(1.0, float(request_timeout_s))
        self.api_key = api_key if api_key is not None else gemini_api_key()
        self._condition = Condition()
        self._result_lock = Lock()
        self._stop = Event()
        self._pending = None
        self._contexts = {}
        self._depth_outputs = {}
        self._detections = {}
        self._completed = []
        self._last_seen_frame_id = -1
        self._last_queued_s = -float("inf")
        self._last_sent_s = -float("inf")
        self._sent_frames = 0
        self._received_frames = 0
        self._loop = None
        self._run_task = None
        self._result = RecognitionResult(
            status="waiting" if self.api_key else "disabled",
            error="" if self.api_key else "GEMINI_API_KEY is not set",
        )
        self._thread = Thread(
            target=self._thread_main, name="gemini-recognition", daemon=True
        )

    def start(self):
        if self.api_key and not self._thread.is_alive():
            self._thread.start()

    def submit(self, frame):
        """Queue one exact CREStereo input image for Gemini."""
        if not self.api_key or frame is None:
            return
        now = time.monotonic()
        with self._condition:
            frame_id = int(frame.frame_id)
            if frame_id <= self._last_seen_frame_id:
                return
            # Mark every CREStereo input as seen. Frames skipped by the selected
            # interval must not be submitted later after they have become stale.
            self._last_seen_frame_id = frame_id
            # A prior Gemini result can become permanently unpairable if pose
            # tracking resets while its CREStereo job is running. Retire such
            # completed, depth-less joins when a newer CREStereo job appears.
            stale = [
                old_id for old_id in self._detections
                if old_id < frame_id and old_id not in self._depth_outputs
            ]
            for old_id in stale:
                self._contexts.pop(old_id, None)
                self._detections.pop(old_id, None)
            # Encoding every UI refresh would waste CPU even though Gemini Live
            # accepts video at only one frame per second. Queue at the selected
            # analysis cadence and retain only the newest unsent frame.
            if now - self._last_queued_s < self.interval_s:
                return
            self._last_queued_s = now
        image = frame.gray
        ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ok:
            self._publish_error("Could not encode the recognition frame")
            return
        with self._condition:
            if self._stop.is_set():
                return
            context = _FrameContext(
                frame_id, float(frame.timestamp_s), encoded.tobytes(), now
            )
            # Latest-frame semantics bound latency and avoid a stale backlog.
            previous_pending = self._pending
            self._pending = context
            if previous_pending is not None:
                self._contexts.pop(previous_pending.frame_id, None)
                self._depth_outputs.pop(previous_pending.frame_id, None)
                self._detections.pop(previous_pending.frame_id, None)
            self._contexts[frame_id] = context
            self._condition.notify_all()
        with self._result_lock:
            if self._result.status == "waiting":
                self._result = RecognitionResult(
                    status="queued",
                    sent_frames=self._sent_frames,
                    received_frames=self._received_frames,
                )

    def submit_depth(self, output):
        """Attach a completed CREStereo result to its submitted Gemini frame."""
        if not self.api_key or output is None:
            return
        frame_id = int(output.frame_id)
        with self._condition:
            if frame_id not in self._contexts:
                return
            self._depth_outputs[frame_id] = output
            complete = self._take_complete_locked(frame_id)
        if complete is not None:
            self._publish_complete(*complete)

    def latest(self):
        with self._result_lock:
            return self._result

    def drain_completed(self):
        """Return completed observations for compute-thread integration."""
        with self._result_lock:
            completed = tuple(self._completed)
            self._completed.clear()
            return completed

    def close(self):
        self._stop.set()
        with self._condition:
            self._condition.notify_all()
        loop, task = self._loop, self._run_task
        if loop is not None and task is not None and loop.is_running():
            loop.call_soon_threadsafe(task.cancel)
        if self._thread.is_alive():
            self._thread.join(timeout=3.0)

    def _next_context(self):
        with self._condition:
            while self._pending is None and not self._stop.is_set():
                self._condition.wait(timeout=0.5)
            if self._stop.is_set():
                return None
            context = self._pending
            self._pending = None
            wait_s = self.interval_s - (time.monotonic() - self._last_sent_s)
        if wait_s > 0 and self._stop.wait(wait_s):
            return None
        self._last_sent_s = time.monotonic()
        return context

    def _publish_error(self, message):
        with self._condition:
            pending_id = (None if self._pending is None else
                          self._pending.frame_id)
            self._contexts = ({pending_id: self._pending}
                              if pending_id is not None else {})
            self._depth_outputs = {
                key: value for key, value in self._depth_outputs.items()
                if key == pending_id
            }
            self._detections.clear()
        with self._result_lock:
            previous = self._result
            self._result = RecognitionResult(
                frame_id=previous.frame_id,
                timestamp_s=previous.timestamp_s,
                status="error",
                error=str(message),
                sent_frames=self._sent_frames,
                received_frames=self._received_frames,
                latency_ms=previous.latency_ms,
            )

    def _take_complete_locked(self, frame_id):
        if (frame_id not in self._contexts or
                frame_id not in self._depth_outputs or
                frame_id not in self._detections):
            return None
        return (
            self._contexts.pop(frame_id),
            self._depth_outputs.pop(frame_id),
            self._detections.pop(frame_id),
        )

    def _publish(self, frame_id, detections):
        with self._condition:
            if frame_id not in self._contexts:
                raise ValueError(
                    f"Gemini returned unknown or stale frame_id {frame_id}"
                )
            self._detections[frame_id] = detections
            self._received_frames += 1
            complete = self._take_complete_locked(frame_id)
        if complete is not None:
            self._publish_complete(*complete)
            return
        with self._result_lock:
            self._result = RecognitionResult(
                frame_id=frame_id,
                status="waiting_depth",
                sent_frames=self._sent_frames,
                received_frames=self._received_frames,
            )

    def _publish_complete(self, context, output, detections):
        latency_ms = (time.monotonic() - context.queued_s) * 1000.0
        with self._result_lock:
            self._completed.append(RecognitionObservation(
                context.frame_id, output.timestamp_s, output, detections,
                latency_ms,
            ))
            self._result = RecognitionResult(
                frame_id=context.frame_id,
                timestamp_s=output.timestamp_s,
                detections=detections,
                status="ready" if detections else "clear",
                sent_frames=self._sent_frames,
                received_frames=self._received_frames,
                latency_ms=latency_ms,
            )

    def _thread_main(self):
        try:
            asyncio.run(self._run_owned())
        except asyncio.CancelledError:
            pass
        except Exception as error:  # The lens must never take down local navigation.
            self._publish_error(error)

    async def _run_owned(self):
        self._loop = asyncio.get_running_loop()
        self._run_task = asyncio.current_task()
        try:
            await self._run()
        finally:
            self._run_task = None
            self._loop = None

    async def _run(self):
        try:
            from google import genai
            from google.genai import types
        except ImportError as error:
            self._publish_error("google-genai is not installed")
            return

        client = genai.Client(api_key=self.api_key,
                              http_options={"api_version": "v1beta"})
        delay_s = 1.0
        try:
            while not self._stop.is_set():
                try:
                    config = types.LiveConnectConfig(
                        # Gemini 4 Live currently requires AUDIO output even for a
                        # tool-only turn. Audio chunks are deliberately discarded.
                        response_modalities=["AUDIO"],
                        tools=[{"function_declarations": [
                            DESCRIBE_OBJECTS_FUNCTION
                        ]}],
                        system_instruction=types.Content(parts=[types.Part(text=(
                            "You are a visual object detector. Your only output is a "
                            "describe_objects function call. For every image turn, call "
                            "describe_objects exactly once and call it before producing any "
                            "audio. Copy frame_id exactly. Detect only the supported enum "
                            "classes. Use tight boxes in [ymin,xmin,ymax,xmax] order, "
                            "normalized from 0 to 1000. Return an empty objects list when "
                            "none are visible. Never narrate, speak, or output JSON as audio."
                        ))]),
                        context_window_compression=(
                            types.ContextWindowCompressionConfig(
                                sliding_window=types.SlidingWindow()
                            )
                        ),
                    )
                    async with client.aio.live.connect(
                        model=self.model, config=config
                    ) as session:
                        delay_s = 1.0
                        while not self._stop.is_set():
                            context = await asyncio.to_thread(self._next_context)
                            if context is None:
                                return
                            self._sent_frames += 1
                            await asyncio.wait_for(
                                session.send_client_content(
                                    turns=types.Content(
                                        role="user",
                                        parts=[
                                            types.Part(inline_data=types.Blob(
                                                data=context.jpeg,
                                                mime_type="image/jpeg",
                                            )),
                                            types.Part(text=(
                                                f"frame_id={context.frame_id}. Inspect this frame "
                                                "and call describe_objects exactly once."
                                            )),
                                        ],
                                    ),
                                    turn_complete=True,
                                ),
                                timeout=self.request_timeout_s,
                            )
                            handled_call = False

                            async def receive_turn():
                                nonlocal handled_call
                                async for message in session.receive():
                                    if message.tool_call:
                                        responses = []
                                        for call in message.tool_call.function_calls:
                                            handled_call = True
                                            if call.name != "describe_objects":
                                                error = f"Unexpected function call: {call.name}"
                                                self._publish_error(error)
                                                result = {
                                                    "status": "invalid",
                                                    "error": error,
                                                }
                                            else:
                                                try:
                                                    frame_id, detections = parse_detections(
                                                        call.args
                                                    )
                                                    self._publish(frame_id, detections)
                                                    result = {"status": "accepted"}
                                                except Exception as error:
                                                    self._publish_error(error)
                                                    result = {
                                                        "status": "invalid",
                                                        "error": str(error),
                                                    }
                                            responses.append(types.FunctionResponse(
                                                id=call.id,
                                                name=call.name,
                                                response=result,
                                                scheduling="SILENT",
                                            ))
                                        if responses:
                                            await session.send_tool_response(
                                                function_responses=responses
                                            )
                                    content = message.server_content
                                    if content and content.turn_complete:
                                        break

                            await asyncio.wait_for(
                                receive_turn(), timeout=self.request_timeout_s
                            )
                            if not handled_call:
                                self._publish_error(
                                    "Gemini completed a turn without returning object boxes"
                                )
                except asyncio.TimeoutError:
                    self._publish_error(
                        f"Gemini recognition timed out after "
                        f"{self.request_timeout_s:g} seconds"
                    )
                    if self._stop.wait(delay_s):
                        return
                    delay_s = min(30.0, delay_s * 2.0)
                except asyncio.CancelledError:
                    raise
                except Exception as error:
                    self._publish_error(error)
                    if self._stop.wait(delay_s):
                        return
                    delay_s = min(30.0, delay_s * 2.0)
        finally:
            client.close()

