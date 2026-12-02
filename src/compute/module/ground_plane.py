"""Constrained floor fitting from measured stereo and optional floor infill."""

from dataclasses import dataclass

import numpy as np

from .map_geometry import gravity_rotation, sample_points


@dataclass(frozen=True)
class FloorEstimate:
    normal_cam: np.ndarray | None
    height_m: float | None
    rotation_grav_cam: np.ndarray | None
    fresh: bool
    usable: bool
    stale_s: float
    inliers: int
    candidates: int


def _fit_plane(points, weights=None):
    center = np.average(points, axis=0, weights=weights)
    centered = points - center
    if weights is not None:
        centered *= np.sqrt(weights[:, None])
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    normal = vt[-1]
    if normal[1] > 0:
        normal = -normal
    return normal, float(-normal @ center)


class GroundPlaneEstimator:
    def __init__(self, config):
        self.settings = config["map"]
        self._rng = np.random.default_rng(17)
        self._normal = None
        self._height = None
        self._last_good_s = None

    def _estimate_from_prior(self, points, prior_normal, prior_height):
        """Refit a spatially spread floor patch despite periodic stereo aliases."""
        s = self.settings
        if prior_normal is None or prior_height is None:
            return None
        near = points[np.abs(points @ prior_normal + prior_height) <=
                      s["floor_prior_band_m"]].astype(np.float64)
        if len(near) < s["floor_prior_min_inliers"]:
            return None
        if (np.ptp(near[:, 0]) < s["floor_prior_min_span_x_m"] or
                np.ptp(near[:, 2]) < s["floor_prior_min_span_z_m"]):
            return None
        normal, height = _fit_plane(near)
        inlier = np.abs(points @ normal + height) <= s["floor_inlier_m"]
        count = int(np.count_nonzero(inlier))
        if count < s["floor_prior_min_inliers"] or count < (
                s["floor_prior_min_fraction"] * len(points)):
            return None
        support = points[inlier]
        if (np.ptp(support[:, 0]) < s["floor_prior_min_span_x_m"] or
                np.ptp(support[:, 2]) < s["floor_prior_min_span_z_m"]):
            return None
        if (normal @ prior_normal < np.cos(np.deg2rad(s["floor_prior_max_tilt_deg"])) or
                -normal[1] < np.cos(np.deg2rad(s["floor_max_absolute_tilt_deg"])) or
                abs(height - prior_height) > s["floor_prior_max_height_change_m"] or
                not s["floor_min_height_m"] <= height <= s["floor_max_height_m"]):
            return None
        return normal, height, count

    def _estimate(self, points, inferred=None, *, rng=None):
        s = self.settings
        rng = self._rng if rng is None else rng
        if len(points) < s["floor_min_inliers"]:
            return None
        if len(points) > s["floor_ransac_samples"]:
            indices = rng.choice(len(points), s["floor_ransac_samples"], replace=False)
            points = points[indices]
        estimate = self._estimate_measured(points, rng)
        if estimate is None or inferred is None or not len(inferred):
            return estimate
        return self._refine_with_infill(points, inferred, estimate)

    def _estimate_measured(self, points, rng):
        s = self.settings
        guided = self._estimate_from_prior(points, self._normal, self._height)
        triplets = rng.integers(0, len(points), (s["floor_iterations"], 3))
        triples = points[triplets].astype(np.float64)
        normals = np.cross(triples[:, 1] - triples[:, 0], triples[:, 2] - triples[:, 0])
        lengths = np.linalg.norm(normals, axis=1)
        valid = lengths > 1e-8
        normals[valid] /= lengths[valid, None]
        normals[normals[:, 1] > 0] *= -1
        prior = self._normal if self._normal is not None else np.array([0., -1., 0.])
        cos_gate = np.cos(np.deg2rad(s["floor_max_tilt_deg"]))
        valid &= (normals @ prior) >= cos_gate
        # A wall can rotate the previous-normal prior a little every frame.
        # Keep an independent upright bound so this cannot accumulate to 90°.
        upright_cos = np.cos(np.deg2rad(s["floor_max_absolute_tilt_deg"]))
        valid &= -normals[:, 1] >= upright_cos
        heights = -np.einsum("ij,ij->i", normals, triples[:, 0])
        valid &= (heights >= s["floor_min_height_m"]) & (heights <= s["floor_max_height_m"])
        if not np.any(valid):
            return guided
        normals = normals[valid]
        heights = heights[valid]
        distance = np.abs(points.astype(np.float64) @ normals.T + heights)
        counts = np.count_nonzero(distance <= s["floor_inlier_m"], axis=0)
        best = int(np.argmax(counts + 0.01 * heights))
        inliers = distance[:, best] <= s["floor_inlier_m"]
        count = int(np.count_nonzero(inliers))
        if count < s["floor_min_inliers"] or count < s["floor_min_fraction"] * len(points):
            return guided
        subset = points[inliers].astype(np.float64)
        normal, height = _fit_plane(subset)
        if (normal @ prior < cos_gate or -normal[1] < upright_cos or
                not s["floor_min_height_m"] <= height <= s["floor_max_height_m"]):
            return guided
        refined_count = int(np.count_nonzero(np.abs(points @ normal + height) <= s["floor_inlier_m"]))
        return normal, height, refined_count

    def _refine_with_infill(self, points, inferred, estimate):
        s = self.settings
        normal, height, count = estimate
        band = s["floor_inlier_m"]
        support = points[np.abs(points @ normal + height) <= band]
        inferred = inferred[np.abs(inferred @ normal + height) <= band]
        if not len(inferred) or not len(support):
            return estimate
        # Cap the total weight of inferred points compared with the measured inliers.
        weight = 0.25 * min(1.0, len(support) / len(inferred))
        samples = np.concatenate((support, inferred)).astype(np.float64)
        weights = np.concatenate((np.ones(len(support)), np.full(len(inferred), weight)))
        refined_normal, refined_height = _fit_plane(samples, weights)
        refined_count = int(np.count_nonzero(
            np.abs(points @ refined_normal + refined_height) <= band))
        prior = self._normal if self._normal is not None else np.array([0., -1., 0.])
        if (refined_count < count or
                refined_normal @ prior < np.cos(np.deg2rad(s["floor_max_tilt_deg"])) or
                -refined_normal[1] < np.cos(np.deg2rad(s["floor_max_absolute_tilt_deg"])) or
                not s["floor_min_height_m"] <= refined_height <= s["floor_max_height_m"]):
            return estimate
        return refined_normal, refined_height, refined_count

    def _floor_samples(self, result):
        s = self.settings
        row_start = int(result.disparity.shape[0] * s["floor_image_start_fraction"])
        infill_mask = result.inferred_floor
        if result.source_depth is not None:
            source = result.source_depth
            measured, _, _ = sample_points(
                source, s["sample_stride"], s["floor_min_range_m"], s["floor_max_range_m"],
                row_start=row_start)
            inferred, _, _ = sample_points(
                result, s["sample_stride"], s["floor_min_range_m"], s["floor_max_range_m"],
                row_start=row_start, min_confidence=1, pixel_mask=infill_mask)
            return measured, inferred
        points, rows, cols = sample_points(
            result, s["sample_stride"], s["floor_min_range_m"], s["floor_max_range_m"],
            row_start=row_start, min_confidence=2 if infill_mask is None else 1)
        if infill_mask is None:
            return points, None
        inferred = infill_mask[rows, cols]
        measured = (result.confidence[rows, cols] == 2) & ~inferred
        return points[measured], points[inferred]

    def propose(self, result):
        """Estimate a plane from measured samples without advancing floor tracking."""
        points, _ = self._floor_samples(result)
        # A standalone proposal is repeatable for the same stereo frame.
        return self._estimate(points, rng=np.random.default_rng(17))

    def propose_from_prior(self, result, normal, height):
        """Use the previous plane to select current measured points for a fresh fit."""
        points, _ = self._floor_samples(result)
        return self._estimate_from_prior(points, normal, height)

    def fit(self, result, timestamp_s):
        s = self.settings
        points, inferred = self._floor_samples(result)
        estimate = self._estimate(points, inferred)
        fresh = estimate is not None
        inliers = 0
        if fresh:
            normal, height, inliers = estimate
            alpha = s["floor_smoothing"]
            if self._normal is not None:
                normal = alpha * normal + (1 - alpha) * self._normal
                normal /= np.linalg.norm(normal)
                height = alpha * height + (1 - alpha) * self._height
            self._normal, self._height = normal, height
            self._last_good_s = timestamp_s
        stale_s = (float("inf") if self._last_good_s is None else
                   max(0.0, timestamp_s - self._last_good_s))
        usable = self._normal is not None and stale_s <= s["floor_stale_s"]
        rotation = gravity_rotation(self._normal) if usable else None
        return FloorEstimate(self._normal if usable else None,
                             self._height if usable else None, rotation,
                             fresh, usable, stale_s, inliers, len(points))
