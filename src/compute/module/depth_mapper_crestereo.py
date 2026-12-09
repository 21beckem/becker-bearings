"""Drop-in CREStereo (ONNX, CPU) replacement for the OpenCV SGBM DepthMapper.

Same public API as the original depth_mapper.py:

    mapper = DepthMapper(config)                 # construct once
    result = mapper.compute(left, right)         # -> DepthResult(disparity, confidence, gray, Q, max_disparity)
    result.depth_m                               # metric Z image, 0 = invalid

To swap: either change the import (`from .depth_mapper_crestereo import DepthMapper, DepthResult`)
or save this file over depth_mapper.py. It reuses your own `.calibration` module (Rectifier, load_calibration),
so the frames the network sees are rectified exactly as the SGBM version's are.

Config: every existing `config["depth"]` key keeps its meaning (scale, num_disp, block, max_rel_err, tex_min,
rectify). New keys, all under config["depth"]:

    model            REQUIRED  path to a CREStereo .onnx (fixed input size; 'init' 2-input or 'combined' 4-input)
    threads          optional  ONNX Runtime CPU threads (default: all cores)
    warmup           optional  run one throw-away inference in __init__ (default True) so the first compute() is not slow
    clip_to_max_disp optional  zero disparities >= max_disparity, so the valid range matches the SGBM version (default True)
    post_filter      optional  apply the same min-disparity / edge-border / flying-pixel filters as the SGBM version (default True)
"""

import os
import time
from dataclasses import dataclass

import cv2
import numpy as np
import onnxruntime as ort

from .calibration import Rectifier, load_calibration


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


class _CREStereoNet:
    """ONNX Runtime wrapper. Input float32 NCHW RGB 0..255; output [1,2,H,W], channel 0 = disparity (model px)."""

    def __init__(self, path, threads=None):
        if not path or not os.path.isfile(path):
            raise ValueError(f"depth.model must point to an existing .onnx file (got {path!r})")
        options = ort.SessionOptions()
        options.intra_op_num_threads = int(threads) if threads else (os.cpu_count() or 1)
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(path, options, providers=["CPUExecutionProvider"])
        inputs = self.session.get_inputs()
        self.names = [i.name for i in inputs]
        self.has_flow = len(inputs) > 2  # 'combined' model: half-res pair + full-res pair
        shape = inputs[-1].shape
        if len(shape) != 4 or not all(isinstance(v, int) for v in shape[2:]):
            raise ValueError(f"CREStereo model must have a fixed NCHW input shape, got {shape}")
        self.h, self.w = int(shape[2]), int(shape[3])
        self.out_name = self.session.get_outputs()[0].name

    def _prep(self, bgr, half=False):
        w, h = (self.w // 2, self.h // 2) if half else (self.w, self.h)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if rgb.shape[1] != w or rgb.shape[0] != h:
            rgb = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)
        return np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], dtype=np.float32)

    def disparity(self, left_bgr, right_bgr):
        """Disparity in the pixel units of the *given* frames (same size as the frames)."""
        h, w = left_bgr.shape[:2]
        if self.has_flow:
            feeds = {self.names[0]: self._prep(left_bgr, True), self.names[1]: self._prep(right_bgr, True),
                     self.names[2]: self._prep(left_bgr), self.names[3]: self._prep(right_bgr)}
        else:
            feeds = {self.names[0]: self._prep(left_bgr), self.names[1]: self._prep(right_bgr)}
        out = self.session.run([self.out_name], feeds)[0][0, 0]
        # Values are in model-input pixels; resize the map AND rescale the values to the frame's pixels.
        if out.shape != (h, w):
            out = cv2.resize(out, (w, h), interpolation=cv2.INTER_LINEAR)
        return out * (w / self.w)


def _as_bgr(image):
    return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image


def _as_gray(image):
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image


class DepthMapper:
    def __init__(self, config):
        settings = config["depth"]
        self.scale = float(settings["scale"])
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
        self._clip_to_max = bool(settings.get("clip_to_max_disp", True))
        self._post_filter = bool(settings.get("post_filter", True))
        calibration = load_calibration(config["calibration"])
        self._rectifier = Rectifier(calibration) if settings["rectify"] else None
        q = self._rectifier.Q if self._rectifier is not None else calibration["Q"]
        self.Q = np.array(q, dtype=np.float64, copy=True)
        if self.Q.shape != (4, 4) or not np.isfinite(self.Q).all():
            raise ValueError("Calibration Q must be a finite 4x4 matrix")
        self.Q[:, 3] *= self.scale
        self._net = _CREStereoNet(settings.get("model"), settings.get("threads"))
        self._kernel = np.ones((3, 3), np.uint8)
        self.last_inference_s = 0.0  # network time of the most recent compute(), for benchmarking
        if settings.get("warmup", True):
            blank = np.zeros((self._net.h, self._net.w, 3), np.uint8)  # network resizes to its own size anyway
            self._net.disparity(blank, blank)

    def prepare(self, left, right):
        """Validate, rectify, and scale one stereo pair for CREStereo."""
        for image in (left, right):
            if not isinstance(image, np.ndarray) or image.dtype != np.uint8:
                raise ValueError("Frames must be uint8 NumPy images")
            if image.ndim not in (2, 3) or (image.ndim == 3 and image.shape[2] != 3):
                raise ValueError("Frames must be grayscale or three-channel BGR")
            if image.size == 0:
                raise ValueError("Frames cannot be empty")
        if left.shape[:2] != right.shape[:2]:
            raise ValueError("Left and right frames must have the same size")
        if self._rectifier is not None:
            left, right = self._rectifier.rectify(left, right)  # gray or BGR, whichever your Rectifier returns
        if self.scale != 1:
            left = cv2.resize(left, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)
            right = cv2.resize(right, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)
        return left, right

    def compute_prepared(self, left, right):
        """Compute depth for a pair returned by :meth:`prepare`."""
        gray = _as_gray(left)

        t0 = time.perf_counter()
        disparity = self._net.disparity(_as_bgr(left), _as_bgr(right)).astype(np.float32)
        self.last_inference_s = time.perf_counter() - t0

        disparity[~np.isfinite(disparity)] = 0
        disparity[disparity < self._min_disparity] = 0
        if self._clip_to_max:
            disparity[disparity >= self.max_disparity] = 0
        if self._post_filter:
            xs = np.arange(disparity.shape[1], dtype=np.float32)[None, :]
            disparity[xs - disparity < self.block // 2] = 0
            valid = disparity > 0
            hi = cv2.dilate(np.where(valid, disparity, 0).astype(np.float32), self._kernel)
            lo = cv2.erode(np.where(valid, disparity, 1e4).astype(np.float32), self._kernel)
            # Reject depth-edge artifacts ("flying pixels") using the original thresholds.
            disparity[valid & (hi - lo > np.maximum(1.5, 0.05 * disparity))] = 0
        gradient = cv2.Sobel(cv2.GaussianBlur(gray, (3, 3), 0), cv2.CV_32F, 1, 0, ksize=3)
        texture = cv2.boxFilter(np.abs(gradient), -1, (2 * self.block + 1, 2 * self.block + 1))
        confidence = np.where(disparity > 0, np.where(texture >= self._texture_min, 2, 1), 0).astype(np.uint8)
        return DepthResult(disparity, confidence, gray, self.Q, self.max_disparity)

    def compute(self, left, right):
        """Accept uint8 grayscale/BGR frames in left, right order. Never swaps eyes."""
        return self.compute_prepared(*self.prepare(left, right))
