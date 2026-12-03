"""Compute-layer runtime and immutable handoff snapshots for the UI."""

from dataclasses import dataclass

from .benchmark import Benchmark
from .depth_mapper import DepthMapper
from .ground_plane import FloorEstimate, GroundPlaneEstimator
from .obstacle_map import ObstacleMap, ObstacleMapSnapshot
from .point_cloud import PointCloud
from .pose_tracker import PoseTracker
from .trace import ComputeTrace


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
            if self.trace_enabled:
                self.grid.integrate(result, floor, pose, timestamp_s, trace=trace)
            else:
                self.grid.integrate(result, floor, pose, timestamp_s)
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
            obstacle_map=self.grid.snapshot(),
            benchmark=self.benchmark.results(),
            trace=trace if self.trace_enabled else None,
        )

    def finish(self):
        """Print and optionally save compute statistics at shutdown."""
        self.benchmark.display()
        output = self.config.get("benchmark", {}).get("output")
        if output is not None:
            self.benchmark.save(output)
