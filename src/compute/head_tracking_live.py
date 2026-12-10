#!/usr/bin/env python3
"""Run the experimental monocular visual gyro on the left camera image."""

from pathlib import Path
import argparse
import math
import sys

import cv2
import numpy as np

if __package__:
    from .module.benchmark import Benchmark
    from .module.camera_feed import CameraFeed as PhysicalCameraFeed
    from .module.config import load_config
    from .module.head_tracking import HeadTracker, TrackingState
    from .module.latest_camera_feed import LatestCameraFeed
    from .module.recorded_camera_feed import CameraFeed as RecordedCameraFeed
    from .module.recorded_camera_feed import recording_by_name
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from module.benchmark import Benchmark
    from module.camera_feed import CameraFeed as PhysicalCameraFeed
    from module.config import load_config
    from module.head_tracking import HeadTracker, TrackingState
    from module.latest_camera_feed import LatestCameraFeed
    from module.recorded_camera_feed import CameraFeed as RecordedCameraFeed
    from module.recorded_camera_feed import recording_by_name


def _text(image, value, origin, color=(235, 235, 235), scale=0.55, thickness=1):
    cv2.putText(image, str(value), origin, cv2.FONT_HERSHEY_SIMPLEX,
                scale, color, thickness, cv2.LINE_AA)


def draw_window(left, pose, tracker, benchmark):
    """Compose the camera preview and a small rotation/heading instrument."""
    if left.ndim == 2:
        preview = cv2.cvtColor(left, cv2.COLOR_GRAY2BGR)
    else:
        preview = left.copy()
    preview_height = 520
    preview_width = max(1, int(preview.shape[1] * preview_height / preview.shape[0]))
    preview = cv2.resize(preview, (preview_width, preview_height), interpolation=cv2.INTER_AREA)

    panel_width = 520
    panel = np.full((preview_height, panel_width, 3), (25, 28, 31), dtype=np.uint8)
    center = (panel_width // 2, 250)
    radius = 155
    cv2.circle(panel, center, radius, (90, 95, 100), 2, cv2.LINE_AA)
    cv2.line(panel, (center[0] - radius, center[1]),
             (center[0] + radius, center[1]), (55, 60, 65), 1, cv2.LINE_AA)
    cv2.line(panel, (center[0], center[1] - radius),
             (center[0], center[1] + radius), (55, 60, 65), 1, cv2.LINE_AA)

    roll, pitch, _ = pose.roll_pitch_yaw_rad
    angle_limit = math.radians(50.0)
    dot_x = center[0] + int(np.clip(roll / angle_limit, -1.0, 1.0) * radius)
    dot_y = center[1] - int(np.clip(pitch / angle_limit, -1.0, 1.0) * radius)
    heading_x = center[0] + int(math.sin(pose.heading_rad) * radius * 0.9)
    heading_y = center[1] - int(math.cos(pose.heading_rad) * radius * 0.9)
    cv2.line(panel, center, (heading_x, heading_y), (65, 205, 255), 4, cv2.LINE_AA)
    cv2.circle(panel, (dot_x, dot_y), 11, (80, 230, 115), -1, cv2.LINE_AA)
    cv2.circle(panel, center, 5, (235, 235, 235), -1, cv2.LINE_AA)

    state_color = {
        TrackingState.OK: (80, 230, 115),
        TrackingState.DEGRADED: (60, 190, 245),
        TrackingState.LOST: (70, 80, 235),
    }[pose.state]
    _text(panel, "overall rotation", (18, 28), scale=0.72, thickness=2)
    _text(panel, "dot = roll / pitch", (18, 52), color=(165, 170, 175))
    _text(panel, "line = heading", (18, 73), color=(165, 170, 175))
    _text(panel, f"state: {pose.state.value}", (18, 430), color=state_color, scale=0.68, thickness=2)
    _text(panel, f"confidence: {pose.confidence:.2f}", (18, 456))
    _text(panel, f"roll:  {math.degrees(roll):+7.1f} deg", (270, 430))
    _text(panel, f"pitch: {math.degrees(pitch):+7.1f} deg", (270, 456))
    _text(panel, f"heading: {math.degrees(pose.heading_rad):+7.1f} deg", (18, 486),
          color=(65, 205, 255), scale=0.68, thickness=2)
    _text(panel, f"features: {tracker.last_inliers}  spread: {tracker.last_spread}", (270, 486),
          color=(180, 185, 190), scale=0.48)

    result = np.hstack((preview, panel))
    timing = benchmark.results().get("head_tracking", {})
    if timing.get("mean_ms") is not None:
        _text(result, f"HeadTracker {timing['mean_ms']:.2f} ms  "
             f"{1000.0 / max(timing['mean_ms'], 1e-6):.1f} Hz",
             (12, 25), color=(255, 240, 150), scale=0.6, thickness=2)
    _text(result, f"method: {tracker.last_method}", (12, result.shape[0] - 12),
          color=(220, 220, 220), scale=0.5)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", action="store_true",
                        help="use the physical stereo camera instead of recording replay")
    parser.add_argument("--recording", default="", metavar="FILE",
                        help="recording name or path to replay")
    parser.add_argument("--max-frames", type=int, default=0,
                        help="stop after this many frames (0 means until closed)")
    parser.add_argument("--benchmark-output", default="", metavar="FILE",
                        help="optional JSON path for Benchmark results")
    args = parser.parse_args()

    config = load_config()
    if args.recording:
        config["camera"]["recording"] = recording_by_name(args.recording)
    feed_class = PhysicalCameraFeed if args.camera else RecordedCameraFeed
    tracker = HeadTracker(config)
    benchmark = Benchmark().setup("capture", "head_tracking", "display")
    frames = 0

    try:
        with LatestCameraFeed(feed_class, config["camera"]) as feed:
            while True:
                try:
                    with benchmark.measure("capture"):
                        left, _, timestamp_s = feed.read()
                except RuntimeError as error:
                    if str(error) == "End of stereo recording":
                        break
                    raise
                with benchmark.measure("head_tracking"):
                    pose = tracker.update(left, timestamp_s)
                with benchmark.measure("display"):
                    image = draw_window(left, pose, tracker, benchmark)
                    cv2.imshow("HeadTracker live", image)
                    key = cv2.waitKey(1) & 0xFF
                frames += 1
                if key in (27, ord("q"), ord("Q")):
                    break
                if args.max_frames and frames >= args.max_frames:
                    break
    finally:
        cv2.destroyAllWindows()
        benchmark.display()
        if args.benchmark_output:
            benchmark.save(Path(args.benchmark_output).resolve())


if __name__ == "__main__":
    main()
