"""Optional, latest-frame diagnostics for the compute pipeline.

The trace is deliberately observational.  Compute modules still return their
normal values; when enabled they additionally publish immutable snapshots of
the intermediate arrays, masks, and decisions that produced those values.
"""

from dataclasses import dataclass, field
from enum import Enum, IntFlag
from typing import Any

import numpy as np


class RejectionReason(IntFlag):
    """Reasons a sample was excluded or given a weaker interpretation."""

    NONE = 0
    INVALID_MATCH = 1 << 0
    BELOW_MIN_DISPARITY = 1 << 1
    OUTSIDE_LEFT_IMAGE = 1 << 2
    FLYING_PIXEL = 1 << 3
    LOW_TEXTURE = 1 << 4
    NONFINITE_REPROJECTION = 1 << 5
    INVALID_HOMOGENEOUS_W = 1 << 6
    OUT_OF_RANGE = 1 << 7
    FLOOR_CANDIDATE_REJECTED = 1 << 8
    OBSTACLE_HEIGHT_REJECTED = 1 << 9
    DANGER_THRESHOLD_REJECTED = 1 << 10
    ARTIFACT_REJECTED = 1 << 11
    UNSUPPORTED_DROPOFF = 1 << 12
    FAR_HINT = 1 << 13
    OUTSIDE_MAP = 1 << 14
    EDGE_WEIGHTED = 1 << 15
    TRACKING_REJECTED = 1 << 16
    VOXEL_DOWNSAMPLED = 1 << 17
    DISPLAY_ONLY = 1 << 18


class TraceDisplayMode(str, Enum):
    """A presentation explicitly supported by a trace layer."""

    IMAGE = "image"
    POINT_CLOUD = "point-cloud"
    INFO = "info"


@dataclass(frozen=True)
class TraceLayer:
    """One named immutable diagnostic value."""

    name: str
    stage: str
    values: Any
    accepted: np.ndarray | None = None
    rejection_reason: np.ndarray | None = None
    coordinate_frame: str | None = None
    source_indices: np.ndarray | None = None
    color_values: np.ndarray | None = None
    color_max: float | None = None
    metadata: dict = field(default_factory=dict)
    display_mode: TraceDisplayMode | None = None
    display_label: str | None = None
    display_group: str | None = None


class ComputeTrace:
    """Latest-frame trace collector.

    ``enabled=False`` is the default so normal runs do not copy large image or
    point arrays.  Recorded NumPy arrays are private read-only copies, making
    the trace safe to inspect after a module has reused its working buffers.
    """

    def __init__(self, frame_id=0, timestamp_s=0.0, enabled=False):
        self.frame_id = int(frame_id)
        self.timestamp_s = float(timestamp_s)
        self.enabled = bool(enabled)
        self.layers: dict[str, TraceLayer] = {}

    @property
    def names(self):
        return tuple(self.layers)

    def record(self, name, values, *, display_mode, stage=None, accepted=None,
               rejection_reason=None, coordinate_frame=None,
               source_indices=None, color_values=None, color_max=None,
               metadata=None, display_label=None,
               display_group=None):
        """Record one layer, returning it, or do nothing when disabled."""
        if not self.enabled:
            return None
        if name in self.layers:
            raise ValueError(f"trace layer already exists: {name}")

        mode = None if display_mode is None else TraceDisplayMode(display_mode)

        def freeze(value):
            if value is None:
                return None
            if isinstance(value, np.ndarray):
                copied = np.array(value, copy=True)
                copied.setflags(write=False)
                return copied
            return value

        layer = TraceLayer(
            name=name,
            stage=stage or name.split(".", 1)[0],
            values=freeze(values),
            accepted=freeze(accepted),
            rejection_reason=freeze(rejection_reason),
            coordinate_frame=coordinate_frame,
            source_indices=freeze(source_indices),
            color_values=freeze(color_values),
            color_max=None if color_max is None else float(color_max),
            metadata=dict(metadata or {}),
            display_mode=mode,
            display_label=display_label,
            display_group=display_group or stage or name.split(".", 1)[0],
        )
        self.layers[name] = layer
        return layer

    def get(self, name, default=None):
        return self.layers.get(name, default)

