"""Sparse stereo reprojection and explicitly named coordinate frames.

OpenCV camera coordinates are X right, Y down, Z forward. Gravity coordinates
are X right, Y up, Z forward with the observed floor at Y=0. This intuitive
gravity basis has determinant -1 relative to the OpenCV camera basis. Yaw is
positive toward camera-right; world X/Z use the same horizontal convention.
"""

from dataclasses import dataclass

import numpy as np

from .trace import ComputeTrace, RejectionReason


@dataclass(frozen=True)
class Pose2D:
    x_m: float = 0.0
    z_m: float = 0.0
    yaw_rad: float = 0.0
    tracking_ok: bool = True


def sample_points(result, stride, min_range_m, max_range_m, row_start=0,
                  min_confidence=2, trace: ComputeTrace | None = None,
                  trace_name="points.sample"):
    """Return camera points and source rows/columns above a confidence threshold."""
    if stride < 1:
        raise ValueError("sample stride must be positive")
    mask = (result.confidence[row_start::stride, ::stride] >= min_confidence) & (
        result.disparity[row_start::stride, ::stride] > 0)
    if trace is not None and trace.enabled:
        sampled_mask = np.zeros(result.disparity.shape, bool)
        sampled_mask[row_start::stride, ::stride] = mask
        trace.record(f"{trace_name}.sample_mask", sampled_mask, display_mode="image", stage="points",
                     coordinate_frame="image")
    rows, cols = np.nonzero(mask)
    rows = row_start + rows * stride
    cols = cols * stride
    if rows.size == 0:
        if trace is not None and trace.enabled:
            trace.record(f"{trace_name}.points", np.empty((0, 3), np.float32), display_mode="point-cloud",
                         stage="points", accepted=np.empty(0, bool),
                         rejection_reason=np.empty(0, np.uint32),
                         source_indices=np.empty((0, 2), np.int32),
                         coordinate_frame="camera")
        return np.empty((0, 3), np.float32), rows, cols
    disp = result.disparity[rows, cols].astype(np.float64)
    pixels = np.stack((cols, rows, disp, np.ones_like(disp)), axis=0)
    homogeneous = np.asarray(result.Q, np.float64) @ pixels
    w = homogeneous[3]
    reasons = np.zeros(len(rows), np.uint32)
    finite = np.isfinite(homogeneous).all(axis=0)
    valid_w = w > 1e-9
    reasons[~finite] |= int(RejectionReason.NONFINITE_REPROJECTION)
    reasons[finite & ~valid_w] |= int(RejectionReason.INVALID_HOMOGENEOUS_W)
    valid = finite & valid_w
    p_cam = np.empty((len(rows), 3), np.float64)
    p_cam[:] = np.nan
    p_cam[valid] = (homogeneous[:3, valid] / w[valid]).T
    in_range = ((p_cam[:, 2] >= min_range_m) &
                (p_cam[:, 2] <= max_range_m))
    reasons[valid & ~in_range] |= int(RejectionReason.OUT_OF_RANGE)
    valid &= in_range
    if trace is not None and trace.enabled:
        trace.record(
            f"{trace_name}.points", p_cam.astype(np.float32), display_mode="point-cloud", stage="points",
            accepted=valid, rejection_reason=reasons,
            source_indices=np.column_stack((rows, cols)),
            coordinate_frame="camera",
            metadata={"min_range_m": float(min_range_m),
                      "max_range_m": float(max_range_m),
                      "min_confidence": int(min_confidence)},
        )
    return p_cam[valid].astype(np.float32), rows[valid], cols[valid]


def gravity_rotation(normal_cam):
    """Map camera XYZ into right/up/forward gravity coordinates."""
    up_cam = np.asarray(normal_cam, np.float64)
    up_cam = up_cam / np.linalg.norm(up_cam)
    right_cam = np.array([1.0, 0.0, 0.0])
    right_cam -= up_cam * np.dot(right_cam, up_cam)
    right_cam /= np.linalg.norm(right_cam)
    forward_cam = -np.cross(right_cam, up_cam)
    return np.stack((right_cam, up_cam, forward_cam))


def camera_to_gravity(p_cam, rotation_grav_cam, camera_height_m):
    p_grav = np.asarray(p_cam) @ rotation_grav_cam.T
    p_grav[..., 1] += camera_height_m
    return p_grav


def gravity_to_world_xz(p_grav, pose):
    c, s = np.cos(pose.yaw_rad), np.sin(pose.yaw_rad)
    x_world = pose.x_m + c * p_grav[..., 0] + s * p_grav[..., 2]
    z_world = pose.z_m - s * p_grav[..., 0] + c * p_grav[..., 2]
    return x_world, z_world
