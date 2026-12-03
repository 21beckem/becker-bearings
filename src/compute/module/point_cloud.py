"""Build a point cloud from a DepthResult and optionally export binary PLY."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .trace import ComputeTrace, RejectionReason


@dataclass
class PointCloud:
    """Points in metres: X right, Y down, Z forward; grayscale uint8 intensity."""

    points: np.ndarray
    intensity: np.ndarray
    # Optional source values retained for visualizers that need to color the
    # cloud by the same disparity/confidence information as the depth image.
    disparity: np.ndarray | None = None
    confidence: np.ndarray | None = None
    max_disparity: float | None = None

    @classmethod
    def from_depth(cls, result, min_confidence=2,
                   trace: ComputeTrace | None = None):
        """Use solid pixels by default; pass 1 to also include weak matches."""
        if min_confidence not in (1, 2):
            raise ValueError("min_confidence must be 1 (weak + solid) or 2 (solid)")
        candidate_mask = ((result.disparity > 0) &
                          (result.confidence >= min_confidence))
        if trace is not None and trace.enabled:
            trace.record("cloud.candidate_mask", candidate_mask, display_mode="image", stage="cloud",
                         coordinate_frame="image",
                         metadata={"min_confidence": int(min_confidence)})
        rows, cols = np.nonzero(candidate_mask)
        disparity = result.disparity[rows, cols].astype(np.float64)
        homogeneous = result.Q @ np.stack((cols, rows, disparity, np.ones_like(disparity)))
        finite = np.isfinite(homogeneous).all(axis=0)
        valid_w = homogeneous[3] > 1e-9
        valid = finite & valid_w
        reasons = np.zeros(len(rows), np.uint32)
        reasons[~finite] |= int(RejectionReason.NONFINITE_REPROJECTION)
        reasons[finite & ~valid_w] |= int(RejectionReason.INVALID_HOMOGENEOUS_W)
        points = np.full((len(rows), 3), np.nan, np.float32)
        points[valid] = (homogeneous[:3, valid] / homogeneous[3, valid]).T.astype(np.float32)
        forward = np.isfinite(points).all(axis=1) & (points[:, 2] > 0)
        reasons[valid & ~forward] |= int(RejectionReason.NONFINITE_REPROJECTION)
        if trace is not None and trace.enabled:
            trace.record("cloud.points", points, display_mode="point-cloud", stage="cloud", accepted=forward,
                         rejection_reason=reasons,
                         source_indices=np.column_stack((rows, cols)),
                         color_values=disparity, color_max=result.max_disparity,
                         coordinate_frame="camera")
        return cls(
            points[forward],
            result.gray[rows, cols][valid][forward],
            disparity[valid][forward].astype(np.float32),
            result.confidence[rows, cols][valid][forward],
            result.max_disparity,
        )

    def downsample(self, voxel_size, trace: ComputeTrace | None = None):
        """Return a new cloud averaging points inside each voxel (metres)."""
        if not np.isfinite(voxel_size) or voxel_size <= 0:
            raise ValueError("voxel_size must be positive and finite")
        if len(self.points) == 0:
            return PointCloud(
                self.points.copy(),
                self.intensity.copy(),
                None if self.disparity is None else self.disparity.copy(),
                None if self.confidence is None else self.confidence.copy(),
                self.max_disparity,
            )
        cells = np.floor(self.points / voxel_size).astype(np.int64)
        _, inverse, counts = np.unique(cells, axis=0, return_inverse=True, return_counts=True)
        if trace is not None and trace.enabled:
            trace.record("cloud.voxel_cells", cells, display_mode="info", stage="cloud",
                         accepted=np.ones(len(cells), bool),
                         rejection_reason=np.full(len(cells),
                                                  int(RejectionReason.VOXEL_DOWNSAMPLED),
                                                  np.uint32),
                         source_indices=np.arange(len(cells), dtype=np.int64),
                         coordinate_frame="voxel",
                         metadata={"voxel_size": float(voxel_size),
                                   "voxel_count": int(len(counts))})
            trace.record("cloud.voxel_inverse", inverse, display_mode="info", stage="cloud",
                         coordinate_frame="voxel")
        points = np.stack([np.bincount(inverse, self.points[:, axis]) / counts
                           for axis in range(3)], axis=1).astype(np.float32)
        intensity = (np.bincount(inverse, self.intensity) / counts).astype(np.uint8)
        disparity = None
        if self.disparity is not None:
            disparity = (np.bincount(inverse, self.disparity) / counts).astype(np.float32)
        confidence = None
        if self.confidence is not None:
            confidence = np.rint(np.bincount(inverse, self.confidence) / counts).astype(np.uint8)
        if trace is not None and trace.enabled:
            trace.record("cloud.downsampled_points", points, display_mode="point-cloud", stage="cloud",
                         accepted=np.ones(len(points), bool),
                         color_values=disparity, color_max=self.max_disparity,
                         coordinate_frame="camera",
                         metadata={"voxel_size": float(voxel_size),
                                   "source_count": int(len(self.points))})
        return PointCloud(points, intensity, disparity, confidence, self.max_disparity)

    def export(self, path):
        """Write binary little-endian PLY, including grayscale RGB per vertex."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        dtype = [("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                 ("red", "u1"), ("green", "u1"), ("blue", "u1")]
        vertices = np.empty(len(self.points), dtype=dtype)
        for axis, name in enumerate(("x", "y", "z")):
            vertices[name] = self.points[:, axis]
        for name in ("red", "green", "blue"):
            vertices[name] = self.intensity
        with path.open("wb") as file:
            file.write((f"ply\nformat binary_little_endian 1.0\nelement vertex {len(vertices)}\n"
                        "property float x\nproperty float y\nproperty float z\n"
                        "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n").encode())
            vertices.tofile(file)
        return path
