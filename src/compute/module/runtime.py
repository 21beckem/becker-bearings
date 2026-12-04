"""Compute-layer runtime and immutable handoff snapshots for the UI."""

from dataclasses import dataclass
from dataclasses import replace
import logging
import os
from pathlib import Path
from threading import Lock, Thread

import numpy as np

from .benchmark import Benchmark
from .depth_mapper import DepthMapper
from .diagnostic_case import export_diagnostic_case
from .ground_plane import FloorEstimate, GroundPlaneEstimator
from .obstacle_map import ObstacleMap, ObstacleMapSnapshot
from .point_cloud import PointCloud
from .pose_tracker import PoseTracker
from .trace import ComputeTrace, RejectionReason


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
    source_frame: int | None = None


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
        self._cre_published = None
        self._cre_published_inputs = None
        self._cre_published_trace = None
        self._cre_depth = None
        self._cre_ground = None
        self._cre_grid = None
        self._cre_worker_generation = None
        self._diagnostic_lock = Lock()
        self._diagnostic_request = None
        self._diagnostic_result = None

    def request_diagnostic_case(self, output_dir=None):
        """Queue one opt-in diagnostic export for the next processed frame."""
        if output_dir is None:
            output_dir = (self.config.get("debug", {})
                          .get("diagnostic_cases_dir"))
        if output_dir is None:
            output_dir = Path.cwd() / "debug_cases"
        with self._diagnostic_lock:
            if (self._diagnostic_request is not None or
                    self._diagnostic_result is not None):
                return False
            self._diagnostic_request = Path(output_dir)
        return True

    def pop_diagnostic_case_result(self):
        """Return a path/error tuple for the last completed request, if any."""
        with self._diagnostic_lock:
            result = self._diagnostic_result
            self._diagnostic_result = None
        return result

    def _take_diagnostic_request(self):
        with self._diagnostic_lock:
            output_dir = self._diagnostic_request
            self._diagnostic_request = None
        return output_dir

    def _publish_diagnostic_result(self, result):
        with self._diagnostic_lock:
            self._diagnostic_result = result

    @staticmethod
    def _classify_crestereo_trace(
            cre_trace, floor_height_tol_m, obstacle_max_height_m=2.0):
        """Return raw camera points and the grid interpretation for each point.

        The codes mirror the per-point decisions in ``ObstacleMap.integrate``;
        they are deliberately based on the recorded classification arrays,
        rather than on the cell state after integration.  That means a point
        still explains its geometric interpretation even when a frame is not
        integrated (for example, because it did not contain enough floor).
        """
        points_layer = cre_trace.get("obstacles.points.camera")
        classification = cre_trace.get("obstacles.classification")
        if points_layer is None or classification is None:
            return None
        points = np.asarray(points_layer.values, dtype=np.float32)
        values = np.asarray(classification.values, dtype=np.float64)
        if len(points) != len(values):
            return None
        heights = values[:, 0]
        danger_threshold = values[:, 3]
        reasons = np.asarray(classification.rejection_reason, dtype=np.uint32)
        accepted = np.asarray(classification.accepted, dtype=bool)
        codes = np.zeros(len(points), np.uint8)  # unknown/rejected
        solid = (reasons & int(RejectionReason.LOW_TEXTURE)) == 0
        # ObstacleMap only counts a far point as a hint when it is in the
        # obstacle-height band.  Keep the same condition here so distant floor
        # or sky points do not get mislabeled as obstacle hints.
        far = (solid & ((reasons & int(RejectionReason.FAR_HINT)) != 0) &
               (heights >= values[:, 2]) &
               (heights <= float(obstacle_max_height_m)))
        outside = (reasons & int(RejectionReason.OUTSIDE_MAP)) != 0
        danger = (accepted & (heights <= -danger_threshold) &
                  ~outside & ~far)
        obstacle = accepted & ~danger & ~outside & ~far
        floor = (~outside & ~far & ~obstacle & ~danger &
                 (np.abs(heights) <= float(floor_height_tol_m)))
        # Reason precedence is important: outside-map and far-range points
        # were not eligible to change a local map cell, even if their geometry
        # also resembles an obstacle.
        codes[far] = 4
        codes[outside] = 5
        codes[floor] = 1
        codes[obstacle] = 2
        codes[danger] = 3
        counts = {name: int(np.count_nonzero(codes == code)) for code, name in (
            (0, "unknown_or_rejected"), (1, "floor"), (2, "obstacle"),
            (3, "danger"), (4, "far_hint"), (5, "outside_map"))}
        return points, codes, counts

    def _process_cre(self, left, right, timestamp_s, pose, generation, map_epoch):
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
                    self._cre_grid = ObstacleMap(self.config, trusted_depth=True)
                self._cre_grid.reset_local(map_epoch)
                self._cre_worker_generation = generation
            result = self._cre_depth.compute(left, right)
            cre_trace = ComputeTrace(
                int(round(timestamp_s * 1000)), timestamp_s, self.trace_enabled)
            floor = (self._cre_ground.fit(result, timestamp_s, trace=cre_trace)
                     if self.trace_enabled else self._cre_ground.fit(result, timestamp_s))
            integration = (self._cre_grid.integrate(
                result, floor, pose, timestamp_s, trace=cre_trace)
                if self.trace_enabled else
                self._cre_grid.integrate(result, floor, pose, timestamp_s))
            snapshot = self._cre_grid.snapshot()
            floor_info = {
                "fresh": bool(floor.fresh),
                "usable": bool(floor.usable),
                "stale_s": float(floor.stale_s),
                "height_m": None if floor.height_m is None else float(floor.height_m),
                "normal_cam": (None if floor.normal_cam is None else
                               tuple(float(value) for value in floor.normal_cam)),
                "inliers": int(floor.inliers),
                "candidates": int(floor.candidates),
            }
            disparity = np.array(result.disparity, copy=True)
            disparity.setflags(write=False)
            cloud = (PointCloud.from_depth(result, min_confidence=1)
                     if self.trace_enabled else None)
            if cloud is not None:
                cloud.points.setflags(write=False)
                cloud.disparity.setflags(write=False)
            map_config = getattr(self, "config", {}).get("map", {})
            classified = (self._classify_crestereo_trace(
                cre_trace, map_config.get("floor_height_tol_m", 0.05),
                map_config.get("obstacle_max_height_m", 2.0))
                if self.trace_enabled else None)
            with self._cre_lock:
                if generation == self._cre_generation:
                    previous = self._cre_published
                    floor_info["source_gap_s"] = (
                        None if previous is None else timestamp_s - previous[1])
                    self._cre_published = (
                        generation, timestamp_s, snapshot, disparity,
                        result.max_disparity, cloud, floor_info, dict(integration),
                        classified)
                    self._cre_published_inputs = (
                        generation, timestamp_s, left, right)
                    self._cre_published_trace = cre_trace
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
        try:
            # The capture buffer can be reused while the worker is still running.
            Thread(target=self._process_cre,
                   args=(left.copy(), right.copy(), timestamp_s, pose,
                         generation, self.tracker.map_epoch),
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
        (_, cre_time, crestereo, disparity, max_disparity, cloud,
         floor_info, integration, classified) = published
        # If inference stops producing frames, old evidence must not keep
        # overriding fresh OpenCV observations indefinitely.
        ttl = max(self.grid.settings[key] for key in
                  ("evidence_ttl_s", "floor_evidence_ttl_s", "danger_ttl_s"))
        if timestamp_s - cre_time > ttl:
            return opencv
        if trace is not None and trace.enabled:
            normal = floor_info["normal_cam"]
            trace.record(
                "crestereo.floor", np.array(
                    [*(normal if normal is not None else (np.nan,) * 3),
                     floor_info["height_m"] if floor_info["height_m"] is not None
                     else np.nan], np.float64),
                display_mode="info", stage="crestereo",
                display_label="CREStereo floor fit",
                coordinate_frame="camera",
                metadata={**floor_info, "source_timestamp_s": cre_time,
                          "age_s": timestamp_s - cre_time,
                          "columns": ("normal_x", "normal_y", "normal_z",
                                      "height_m")},
            )
            trace.record(
                "crestereo.integration", np.array(
                    [integration["obstacle_cells"], integration["floor_cells"],
                     integration["danger_cells"]], np.int32),
                display_mode="info", stage="crestereo",
                display_label="CREStereo frame integration",
                metadata={**integration, "source_timestamp_s": cre_time,
                          "age_s": timestamp_s - cre_time},
            )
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
            if classified is not None:
                points, codes, counts = classified
                trace.record(
                    "crestereo.classified_points", points,
                    display_mode="point-cloud", stage="crestereo",
                    display_label="CREStereo classified point cloud",
                    coordinate_frame="camera", color_values=codes,
                    color_max=5,
                    metadata={
                        "color_map": "classification",
                        "classification_legend": {
                            "0": "unknown/rejected", "1": "floor",
                            "2": "obstacle", "3": "danger",
                            "4": "far hint", "5": "outside map",
                        },
                        "classification_rules": {
                            "floor": "abs(height_m) <= floor_height_tol_m",
                            "obstacle": "accepted and not danger, far, or outside_map",
                            "danger": "accepted and height_m <= -danger_threshold_m",
                            "far_hint": "FAR_HINT and min_obstacle_height_m <= height_m <= obstacle_max_height_m",
                            "outside_map": "OUTSIDE_MAP rejection reason",
                            "unknown/rejected": "not accepted by one of the rules above",
                        },
                        "classification_counts": counts,
                        "floor_height_tol_m": self.config["map"]["floor_height_tol_m"],
                        "obstacle_max_height_m": self.config["map"]["obstacle_max_height_m"],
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

    def process(self, left, right, timestamp_s, source_frame=None):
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
                    self._cre_published_inputs = None
                    self._cre_published_trace = None
            if self.trace_enabled:
                self.grid.integrate(result, floor, pose, timestamp_s, trace=trace)
            else:
                self.grid.integrate(result, floor, pose, timestamp_s)
        self._start_cre(left, right, timestamp_s, pose)
        if self.trace_enabled:
            # Keep the developer cloud in the same immutable trace as the
            # pipeline layers. The normal runtime path does not pay for this
            # extra representation when tracing is explicitly disabled.
            PointCloud.from_depth(result, min_confidence=1, trace=trace)
        snapshot = ComputeSnapshot(
            timestamp_s=timestamp_s,
            result=result,
            floor=floor,
            pose=pose,
            obstacle_map=self._merged_map(timestamp_s, trace),
            benchmark=self.benchmark.results(),
            trace=trace if self.trace_enabled else None,
            source_frame=source_frame,
        )
        diagnostic_dir = self._take_diagnostic_request()
        if diagnostic_dir is not None:
            with self._cre_lock:
                published_inputs = getattr(self, "_cre_published_inputs", None)
                published_trace = getattr(self, "_cre_published_trace", None)
                current_generation = self._cre_generation
                if (published_inputs is not None and
                        published_inputs[0] == current_generation and
                        trace.get("crestereo.disparity") is not None):
                    crestereo_inputs = published_inputs[1:]
                else:
                    crestereo_inputs = None
                    published_trace = None
            try:
                case_dir = export_diagnostic_case(
                    diagnostic_dir,
                    snapshot=snapshot,
                    current_left=left,
                    current_right=right,
                    crestereo_inputs=crestereo_inputs,
                    config=self.config,
                    source_frame=source_frame,
                    crestereo_trace=published_trace,
                )
            except Exception as error:  # the compute loop must survive export failures
                _log.exception("Could not export diagnostic case")
                self._publish_diagnostic_result((None, error))
            else:
                self._publish_diagnostic_result((case_dir, None))
        return snapshot

    def finish(self):
        """Print and optionally save compute statistics at shutdown."""
        self.benchmark.display()
        output = self.config.get("benchmark", {}).get("output")
        if output is not None:
            self.benchmark.save(output)
