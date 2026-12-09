"""Compute-layer runtime and immutable handoff snapshots for the UI."""

from dataclasses import dataclass
from dataclasses import replace
import logging
import os
from threading import Lock, Thread

import cv2
import numpy as np

from .benchmark import Benchmark
from .depth_mapper import DepthMapper
from .ground_plane import FloorEstimate, GroundPlaneEstimator
from .obstacle_map import ObstacleMap, ObstacleMapSnapshot
from .point_cloud import PointCloud
from .pose_tracker import PoseTracker
from .recognition import GeminiRecognitionService
from .semantic_map import SemanticMapSnapshot, SemanticObjectMap
from .trace import ComputeTrace


_log = logging.getLogger(__name__)


def overlay_map(opencv, crestereo):
    """Give every known CREStereo world cell priority over the OpenCV map."""
    if not np.isclose(opencv.cell_m, crestereo.cell_m):
        raise ValueError("Obstacle maps must use the same cell size")
    dx = round((opencv.origin_x_m - crestereo.origin_x_m) / opencv.cell_m)
    dz = round((opencv.origin_z_m - crestereo.origin_z_m) / opencv.cell_m)
    x0, x1 = max(0, -dx), min(opencv.side, crestereo.side - dx)
    z0, z1 = max(0, -dz), min(opencv.side, crestereo.side - dz)
    if x0 >= x1 or z0 >= z1:
        return opencv
    local = np.s_[z0:z1, x0:x1]
    cre = np.s_[z0 + dz:z1 + dz, x0 + dx:x1 + dx]
    known = crestereo.states[cre] != crestereo.UNKNOWN
    if not np.any(known):
        return opencv
    states = opencv.states.copy()
    floor_evidence = opencv.floor_evidence.copy()
    recent_obstacles = opencv.recent_obstacles.copy()
    for target, source in ((states, crestereo.states),
                           (floor_evidence, crestereo.floor_evidence),
                           (recent_obstacles, crestereo.recent_obstacles)):
        patch = target[local]
        patch[known] = source[cre][known]
    for array in (states, floor_evidence, recent_obstacles):
        array.setflags(write=False)
    return replace(opencv, states=states, floor_evidence=floor_evidence,
                   recent_obstacles=recent_obstacles)


@dataclass(frozen=True)
class CREStereoFrameInput:
    """The exact left image accepted by one background CREStereo job."""

    frame_id: int
    timestamp_s: float
    gray: np.ndarray


@dataclass(frozen=True)
class CREStereoFrameOutput:
    """Depth and camera geometry matched to a CREStereo input frame."""

    frame_id: int
    timestamp_s: float
    result: object
    floor: FloorEstimate
    pose: object
    map_epoch: int


@dataclass(frozen=True)
class ComputeSnapshot:
    """One immutable compute result made available to a lens.

    The contained NumPy arrays and map view are owned by this snapshot. Lenses
    should treat them as read-only and use the public map query methods.
    """

    timestamp_s: float
    result: object
    floor: FloorEstimate
    pose: object
    obstacle_map: ObstacleMapSnapshot
    benchmark: dict
    trace: ComputeTrace | None = None
    crestereo_input: CREStereoFrameInput | None = None
    crestereo_output: CREStereoFrameOutput | None = None
    semantic_map: SemanticMapSnapshot | None = None


class ComputeRuntime:
    """Own the always-on compute pipeline, without owning any display."""

    def __init__(self, config, trace_enabled=True):
        self.config = config
        self.trace_enabled = bool(trace_enabled)
        self._frame_id = 0
        self.depth = DepthMapper(config)
        self.ground = GroundPlaneEstimator(config)
        self.tracker = PoseTracker(config)
        self.grid = ObstacleMap(config)
        self.benchmark = Benchmark().setup("capture", "depth", "mapping")
        self._cre_lock = Lock()
        self._cre_busy = False
        depth_settings = config.get("depth", {})
        self._cre_disabled = (not depth_settings.get("enable_crestero", True) or
                              not bool(depth_settings.get("model")))
        self._cre_generation = 0
        self._cre_frame_id = 0
        self._cre_published = None
        self._cre_recognition_input = None
        self._cre_recognition_output = None
        self._cre_depth = None
        self._cre_ground = None
        self._cre_grid = None
        self._cre_worker_generation = None
        recognition_settings = config.get("recognition", {})
        recognition_key = None if recognition_settings.get("enabled", False) else ""
        self.recognition = GeminiRecognitionService(
            model=recognition_settings.get("model", "gemini-4-live"),
            interval_s=recognition_settings.get("interval_s", 1.0),
            request_timeout_s=recognition_settings.get(
                "request_timeout_s", 15.0
            ),
            api_key=recognition_key,
        )
        self.semantic_map = SemanticObjectMap(config)
        self.recognition.start()

    def _publish_cre_input(self, frame_id, timestamp_s, gray, generation):
        image = np.array(gray, copy=True)
        image.setflags(write=False)
        with self._cre_lock:
            if generation == self._cre_generation:
                self._cre_recognition_input = CREStereoFrameInput(
                    frame_id, timestamp_s, image
                )

    def _process_cre(self, left, right, timestamp_s, pose, generation, map_epoch,
                     recognition_frame_id=None):
        try:
            if self._cre_depth is None:
                from .depth_mapper_crestereo import DepthMapper as CREStereoDepthMapper
                cre_config = dict(self.config)
                cre_config["depth"] = dict(self.config["depth"])
                cre_config["depth"].setdefault(
                    "threads", max(1, (os.cpu_count() or 2) // 2))
                try:
                    self._cre_depth = CREStereoDepthMapper(cre_config)
                except Exception:
                    with self._cre_lock:
                        self._cre_disabled = True
                    raise
            if self._cre_worker_generation != generation:
                if self._cre_ground is None:
                    self._cre_ground = GroundPlaneEstimator(self.config)
                if self._cre_grid is None:
                    self._cre_grid = ObstacleMap(self.config)
                self._cre_grid.reset_local(map_epoch)
                self._cre_worker_generation = generation
            if hasattr(self._cre_depth, "prepare"):
                left, right = self._cre_depth.prepare(left, right)
                if recognition_frame_id is not None:
                    gray = (cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
                            if left.ndim == 3 else left)
                    self._publish_cre_input(
                        recognition_frame_id, timestamp_s, gray, generation
                    )
                result = self._cre_depth.compute_prepared(left, right)
            else:
                result = self._cre_depth.compute(left, right)
                if (recognition_frame_id is not None and
                        getattr(result, "gray", None) is not None):
                    self._publish_cre_input(
                        recognition_frame_id, timestamp_s, result.gray, generation
                    )
            floor = self._cre_ground.fit(result, timestamp_s)
            self._cre_grid.integrate(result, floor, pose, timestamp_s)
            snapshot = self._cre_grid.snapshot()
            disparity = np.array(result.disparity, copy=True)
            disparity.setflags(write=False)
            cloud = (PointCloud.from_depth(result, min_confidence=1)
                     if self.trace_enabled else None)
            if cloud is not None:
                cloud.points.setflags(write=False)
                cloud.disparity.setflags(write=False)
            with self._cre_lock:
                if generation == self._cre_generation:
                    self._cre_published = (
                        generation, timestamp_s, snapshot, disparity,
                        result.max_disparity, cloud)
                    if recognition_frame_id is not None:
                        self._cre_recognition_output = CREStereoFrameOutput(
                            recognition_frame_id, timestamp_s, result, floor,
                            pose, map_epoch,
                        )
        except Exception:
            _log.exception("CREStereo background mapping failed")
        finally:
            with self._cre_lock:
                self._cre_busy = False

    def _start_cre(self, left, right, timestamp_s, pose):
        if not pose.tracking_ok:
            return
        with self._cre_lock:
            if self._cre_busy or self._cre_disabled:
                return
            self._cre_busy = True
            generation = self._cre_generation
            frame_id = getattr(self, "_cre_frame_id", 0)
            self._cre_frame_id = frame_id + 1
        try:
            # The capture buffer can be reused while the worker is still running.
            Thread(target=self._process_cre,
                   args=(left.copy(), right.copy(), timestamp_s, pose,
                         generation, self.tracker.map_epoch, frame_id),
                   name="crestereo-mapping", daemon=True).start()
        except Exception:
            with self._cre_lock:
                self._cre_busy = False
            _log.exception("Could not start CREStereo background mapping")

    def _merged_map(self, timestamp_s, trace=None):
        opencv = self.grid.snapshot()
        with self._cre_lock:
            published = self._cre_published
        if published is None or published[0] != self._cre_generation:
            return opencv
        _, cre_time, crestereo, disparity, max_disparity, cloud = published
        # If inference stops producing frames, old evidence must not keep
        # overriding fresh OpenCV observations indefinitely.
        ttl = max(self.grid.settings[key] for key in
                  ("evidence_ttl_s", "floor_evidence_ttl_s", "danger_ttl_s"))
        if timestamp_s - cre_time > ttl:
            return opencv
        if trace is not None and trace.enabled:
            trace.record(
                "crestereo.disparity", disparity,
                display_mode="image", stage="crestereo",
                display_label="CREStereo disparity",
                coordinate_frame="image", accepted=disparity > 0,
                metadata={
                    "color_map": "disparity",
                    "max_disparity": max_disparity,
                    "source_timestamp_s": cre_time,
                    "age_s": timestamp_s - cre_time,
                },
            )
            if cloud is not None:
                trace.record(
                    "crestereo.points", cloud.points,
                    display_mode="point-cloud", stage="crestereo",
                    display_label="CREStereo point cloud",
                    coordinate_frame="camera",
                    color_values=cloud.disparity,
                    color_max=cloud.max_disparity,
                    metadata={
                        "source_timestamp_s": cre_time,
                        "age_s": timestamp_s - cre_time,
                    },
                )
            trace.record(
                "crestereo.state_grid", crestereo.state_grid(),
                display_mode="image", stage="crestereo",
                display_label="CREStereo obstacle grid",
                coordinate_frame="map_cell",
                metadata={
                    "color_map": "map_states",
                    "source_timestamp_s": cre_time,
                    "age_s": timestamp_s - cre_time,
                    "origin_x_m": crestereo.origin_x_m,
                    "origin_z_m": crestereo.origin_z_m,
                    "cell_m": crestereo.cell_m,
                },
            )
        return overlay_map(opencv, crestereo)

    def process(self, left, right, timestamp_s):
        trace = ComputeTrace(self._frame_id, timestamp_s, self.trace_enabled)
        self._frame_id += 1
        with self.benchmark.measure("depth"):
            result = (self.depth.compute(left, right, trace=trace)
                      if self.trace_enabled else self.depth.compute(left, right))
        with self.benchmark.measure("mapping"):
            floor = (self.ground.fit(result, timestamp_s, trace=trace)
                     if self.trace_enabled else self.ground.fit(result, timestamp_s))
            pose = (self.tracker.update(result, floor, timestamp_s, trace=trace)
                    if self.trace_enabled else self.tracker.update(result, floor, timestamp_s))
            if self.tracker.reset_map or self.tracker.loop_closure:
                self.grid.reset_local(self.tracker.map_epoch)
                with self._cre_lock:
                    self._cre_generation += 1
                    self._cre_published = None
                    self._cre_recognition_input = None
                    self._cre_recognition_output = None
                    self.semantic_map.set_epoch(self.tracker.map_epoch)
            if self.trace_enabled:
                self.grid.integrate(result, floor, pose, timestamp_s, trace=trace)
            else:
                self.grid.integrate(result, floor, pose, timestamp_s)
        self._start_cre(left, right, timestamp_s, pose)
        with self._cre_lock:
            crestereo_input = self._cre_recognition_input
            crestereo_output = self._cre_recognition_output
        self.recognition.submit(crestereo_input)
        self.recognition.submit_depth(crestereo_output)
        for observation in self.recognition.drain_completed():
            if observation.output.map_epoch == self.tracker.map_epoch:
                self.semantic_map.observe(
                    observation.output, observation.detections
                )
        semantic_map = self.semantic_map.snapshot(self.recognition.latest())
        if self.trace_enabled:
            # Keep the developer cloud in the same immutable trace as the
            # pipeline layers. The normal runtime path does not pay for this
            # extra representation when tracing is explicitly disabled.
            PointCloud.from_depth(result, min_confidence=1, trace=trace)
        return ComputeSnapshot(
            timestamp_s=timestamp_s,
            result=result,
            floor=floor,
            pose=pose,
            obstacle_map=self._merged_map(timestamp_s, trace),
            benchmark=self.benchmark.results(),
            trace=trace if self.trace_enabled else None,
            crestereo_input=crestereo_input,
            crestereo_output=crestereo_output,
            semantic_map=semantic_map,
        )

    def finish(self):
        """Print and optionally save compute statistics at shutdown."""
        self.recognition.close()
        self.benchmark.display()
        output = self.config.get("benchmark", {}).get("output")
        if output is not None:
            self.benchmark.save(output)
