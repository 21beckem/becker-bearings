"""Reusable CPU stereo matcher. Construct once, then compute(left, right)."""

from dataclasses import dataclass

import cv2
import numpy as np

from .calibration import Rectifier, load_calibration
from .trace import ComputeTrace, RejectionReason


@dataclass
class DepthResult:
    """Arrays at working resolution; disparity is pixels, 0 means invalid.

    confidence: 0 invalid, 1 weak (low texture), 2 solid.
    Q: reprojection matrix adjusted to the working resolution.
    """

    disparity: np.ndarray
    confidence: np.ndarray
    gray: np.ndarray
    Q: np.ndarray
    max_disparity: int

    @property
    def depth_m(self):
        """Metric Z image, with invalid pixels set to 0; calculated on demand."""
        xyz = cv2.reprojectImageTo3D(self.disparity, self.Q)
        z = xyz[:, :, 2]
        return np.where((self.disparity > 0) & np.isfinite(z) & (z > 0), z, 0)


class DepthMapper:
    def __init__(self, config):
        settings = config["depth"]
        self.scale = float(settings["scale"])
        self.output_x = int(settings.get("output_x")) if settings.get("output_x") else None
        self.output_y = int(settings.get("output_y")) if settings.get("output_y") else None
        self.max_disparity = int(np.ceil(settings["num_disp"] * self.scale / 16) * 16)
        self.block = settings["block"]
        if not 0 < self.scale <= 1:
            raise ValueError("depth.scale must be greater than 0 and at most 1")
        if settings["num_disp"] <= 0:
            raise ValueError("depth.num_disp must be positive")
        if self.block < 1 or self.block % 2 != 1:
            raise ValueError("depth.block must be a positive odd integer")
        if settings["max_rel_err"] <= 0:
            raise ValueError("depth.max_rel_err must be positive")
        self._min_disparity = max(1.0, 0.35 / settings["max_rel_err"])
        self._texture_min = settings["tex_min"]
        calibration = load_calibration(config["calibration"])
        self._rectifier = Rectifier(calibration) if settings["rectify"] else None
        q = self._rectifier.Q if self._rectifier is not None else calibration["Q"]
        self.Q = np.array(q, dtype=np.float64, copy=True)
        if self.Q.shape != (4, 4) or not np.isfinite(self.Q).all():
            raise ValueError("Calibration Q must be a finite 4x4 matrix")
        self.Q[:, 3] *= self.scale
        self._matcher = cv2.StereoSGBM_create(
            minDisparity=0, numDisparities=self.max_disparity, blockSize=self.block,
            P1=8 * self.block ** 2, P2=32 * self.block ** 2,
            disp12MaxDiff=1, preFilterCap=31, uniquenessRatio=10,
            speckleWindowSize=120, speckleRange=2,
            mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
        self._kernel = np.ones((3, 3), np.uint8)

    def compute(self, left, right, trace: ComputeTrace | None = None):
        """Accept uint8 grayscale/BGR frames in left, right order. Never swaps eyes."""
        for image in (left, right):
            if not isinstance(image, np.ndarray) or image.dtype != np.uint8:
                raise ValueError("Frames must be uint8 NumPy images")
            if image.ndim not in (2, 3) or (image.ndim == 3 and image.shape[2] != 3):
                raise ValueError("Frames must be grayscale or three-channel BGR")
            if image.size == 0:
                raise ValueError("Frames cannot be empty")
        if left.shape[:2] != right.shape[:2]:
            raise ValueError("Left and right frames must have the same size")
        if trace is not None and trace.enabled:
            trace.record("depth.input.left", left, display_mode="image", stage="depth",
                         display_label="Raw Left", display_group="camera",
                         coordinate_frame="image")
            trace.record("depth.input.right", right, display_mode="image", stage="depth",
                         display_label="Raw Right", display_group="camera",
                         coordinate_frame="image")
        if self._rectifier is not None:
            left, right = self._rectifier.rectify(left, right)
        else:
            left = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY) if left.ndim == 3 else left
            right = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY) if right.ndim == 3 else right
        if self.output_x is not None and self.output_y is not None:
            left = cv2.resize(left, (self.output_x, self.output_y), interpolation=cv2.INTER_AREA)
            right = cv2.resize(right, (self.output_x, self.output_y), interpolation=cv2.INTER_AREA)
        elif self.scale != 1:
            left = cv2.resize(left, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)
            right = cv2.resize(right, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)
        if trace is not None and trace.enabled:
            trace.record("depth.preprocessed.left", left, display_mode="image", stage="depth",
                         display_label="Processed Left", display_group="camera",
                         coordinate_frame="image")
            trace.record("depth.preprocessed.right", right, display_mode="image", stage="depth",
                         display_label="Processed Right", display_group="camera",
                         coordinate_frame="image")
        # Recover the columns SGBM would otherwise leave empty on the left.
        pad = self.max_disparity
        padded_left = cv2.copyMakeBorder(left, 0, 0, pad, 0, cv2.BORDER_REPLICATE)
        padded_right = cv2.copyMakeBorder(right, 0, 0, pad, 0, cv2.BORDER_REPLICATE)
        disparity = self._matcher.compute(padded_left, padded_right)[:, pad:].astype(np.float32) / 16
        raw_disparity = disparity.copy()
        reasons = np.zeros(disparity.shape, np.uint32)
        reasons[disparity <= 0] |= int(RejectionReason.INVALID_MATCH)
        if trace is not None and trace.enabled:
            trace.record("depth.disparity.raw", raw_disparity, display_mode="image", stage="depth",
                         coordinate_frame="image",
                         metadata={"color_map": "disparity",
                                   "max_disparity": self.max_disparity})
            raw_rows, raw_cols = np.nonzero(raw_disparity > 0)
            raw_values = raw_disparity[raw_rows, raw_cols].astype(np.float64)
            raw_homogeneous = self.Q @ np.stack(
                (raw_cols, raw_rows, raw_values, np.ones_like(raw_values))
            )
            raw_finite = np.isfinite(raw_homogeneous).all(axis=0)
            raw_valid_w = raw_homogeneous[3] > 1e-9
            raw_valid = raw_finite & raw_valid_w
            raw_points = np.full((len(raw_rows), 3), np.nan, np.float32)
            raw_points[raw_valid] = (
                raw_homogeneous[:3, raw_valid] /
                raw_homogeneous[3, raw_valid]
            ).T.astype(np.float32)
            raw_forward = np.isfinite(raw_points).all(axis=1) & (raw_points[:, 2] > 0)
            raw_reasons = reasons[raw_rows, raw_cols].copy()
            raw_reasons[~raw_finite] |= int(RejectionReason.NONFINITE_REPROJECTION)
            raw_reasons[raw_finite & ~raw_valid_w] |= int(
                RejectionReason.INVALID_HOMOGENEOUS_W
            )
            raw_reasons[raw_valid & ~raw_forward] |= int(
                RejectionReason.NONFINITE_REPROJECTION
            )
            trace.record(
                "depth.disparity.raw.cloud", raw_points,
                display_mode="point-cloud", stage="depth",
                accepted=raw_forward, rejection_reason=raw_reasons,
                source_indices=np.column_stack((raw_rows, raw_cols)),
                color_values=raw_values, color_max=self.max_disparity,
                coordinate_frame="camera",
                metadata={"color_map": "disparity",
                          "max_disparity": self.max_disparity},
                display_label="Raw Disparity Cloud", display_group="depth")
        disparity[disparity < self._min_disparity] = 0
        below_min = (raw_disparity > 0) & (raw_disparity < self._min_disparity)
        reasons[below_min] |= int(RejectionReason.BELOW_MIN_DISPARITY)
        xs = np.arange(disparity.shape[1], dtype=np.float32)[None, :]
        outside_left = (disparity > 0) & (xs - disparity < self.block // 2)
        disparity[outside_left] = 0
        reasons[outside_left] |= int(RejectionReason.OUTSIDE_LEFT_IMAGE)
        valid = disparity > 0
        hi = cv2.dilate(np.where(valid, disparity, 0).astype(np.float32), self._kernel)
        lo = cv2.erode(np.where(valid, disparity, 1e4).astype(np.float32), self._kernel)
        # Reject depth-edge artifacts ("flying pixels") using the original thresholds.
        flying = valid & (hi - lo > np.maximum(1.5, 0.05 * disparity))
        disparity[flying] = 0
        reasons[flying] |= int(RejectionReason.FLYING_PIXEL)
        gradient = cv2.Sobel(cv2.GaussianBlur(left, (3, 3), 0), cv2.CV_32F, 1, 0, ksize=3)
        texture = cv2.boxFilter(np.abs(gradient), -1, (2 * self.block + 1, 2 * self.block + 1))
        confidence = np.where(disparity > 0, np.where(texture >= self._texture_min, 2, 1), 0).astype(np.uint8)
        weak = (disparity > 0) & (texture < self._texture_min)
        reasons[weak] |= int(RejectionReason.LOW_TEXTURE)
        if trace is not None and trace.enabled:
            trace.record("depth.texture", texture, display_mode="image", stage="depth", coordinate_frame="image")
            trace.record("depth.confidence", confidence, display_mode="image", stage="depth",
                         accepted=confidence > 0, rejection_reason=reasons,
                         coordinate_frame="image")
            trace.record("depth.disparity.final", disparity, display_mode="image", stage="depth",
                         accepted=disparity > 0, rejection_reason=reasons,
                         coordinate_frame="image",
                         metadata={"color_map": "disparity",
                                   "max_disparity": self.max_disparity})
            trace.record("depth.rejection_reason", reasons, display_mode="image", stage="depth",
                         coordinate_frame="image")
        return DepthResult(disparity, confidence, left, self.Q, self.max_disparity)
