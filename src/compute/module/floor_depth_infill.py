"""Complete gaps inside a patch supported by measured floor disparity."""

from dataclasses import replace
from enum import Enum, auto

import cv2
import numpy as np

from .floor_completion import floor_patch
from .floor_stripes import floor_stripes
from .ground_plane import GroundPlaneEstimator


class _StepEvidence(Enum):
    NONE = auto()
    AMBIGUOUS = auto()
    RISERS = auto()


def _step_evidence(gray, above_floor, below_floor, measured_floor):
    """Find potential risers and check whether coplanar lines explain the pattern."""
    height, width = gray.shape
    line_length = max(24, width // 3)
    edges = cv2.Canny(gray, 35, 90)
    edges[:height // 3] = 0
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, line_length // 3,
                           minLineLength=line_length, maxLineGap=max(3, width // 35))
    if lines is None:
        return _StepEvidence.NONE, [], False
    band = max(1, height // 80)
    offsets = np.arange(-3 * band, 3 * band + 1)[:, None]
    shoulder_offsets = np.arange(2 * band, 4 * band)[:, None]
    boundaries = []
    for x0, y0, x1, y1 in lines.reshape(-1, 4).tolist():
        if x0 > x1:
            x0, y0, x1, y1 = x1, y1, x0, y0
        if x1 - x0 < line_length or abs(y1 - y0) > 0.4 * (x1 - x0):
            continue
        cols = np.arange(x0, x1 + 1)
        slope = (y1 - y0) / (x1 - x0)
        line_rows = np.rint(y0 + slope * (cols - x0)).astype(np.int32)
        rows = np.clip(line_rows + offsets, 0, height - 1)
        center = rows[2 * band:4 * band + 1]
        raised = above_floor[center, cols].mean()
        sunken = below_floor[center, cols].mean()
        near_side = measured_floor[rows[4 * band + 1:], cols].any(axis=0)
        far_side = measured_floor[rows[:2 * band], cols].any(axis=0)
        # A narrow dip between returns at floor height is consistent with a grate slit.
        if sunken >= 0.25 and raised <= 0.08 and np.mean(near_side & far_side) >= 0.60:
            continue
        conflict = max(raised, sunken)
        jump = gray[rows[4 * band + 1:], cols].mean(axis=0) - gray[rows[:2 * band], cols].mean(axis=0)
        contrast = max(np.mean(jump > 12), np.mean(jump < -12))
        if conflict >= 0.4 or contrast >= 0.6:
            middle_row = y0 + slope * (width / 2 - x0)
            seam = abs(slope) > 0.23 and sunken > 0.35 and raised < 0.13 and contrast < 0.67
            below_only = sunken >= 0.24 and raised < 0.14
            # Tile bands and grate slits can carry bad disparities at the line.
            # Look beyond it for measured floor on both shoulders.
            shoulders = ((line_rows - shoulder_offsets).clip(0, height - 1),
                         (line_rows + shoulder_offsets).clip(0, height - 1))
            coplanar = raised < 0.08
            for shoulder in shoulders:
                floor = measured_floor[shoulder, cols].mean()
                off_floor = (above_floor[shoulder, cols] | below_floor[shoulder, cols]).mean()
                coplanar &= floor >= 0.10 and floor > 1.2 * off_floor
            depth_break = raised >= 0.35 or sunken >= 0.57
            boundaries.append((middle_row, slope, conflict, contrast, seam, below_only,
                               depth_break, coplanar))
    evidence, risers = _pair_boundaries(boundaries, height)
    coplanar_crossing = False
    if evidence is _StepEvidence.RISERS and any(edge[-1] for edge in boundaries):
        _, remaining_risers = _pair_boundaries([edge for edge in boundaries if not edge[-1]], height)
        coplanar_crossing = not remaining_risers
    return evidence, risers, coplanar_crossing


def _pair_boundaries(boundaries, height):
    risers = []
    evidence = _StepEvidence.NONE
    for index, boundary in enumerate(boundaries):
        middle_row, slope, conflict, contrast, seam, below_only, depth_break, _ = boundary
        for (other_row, other_slope, other_conflict, other_contrast,
             other_seam, other_below_only, other_depth_break, _) in boundaries[:index]:
            if (not (seam and other_seam) and
                    0.045 * height < abs(middle_row - other_row) < 0.29 * height and
                    abs(slope - other_slope) <= 0.13 and
                    (max(conflict, other_conflict) >= 0.4 or
                     min(contrast, other_contrast) >= 0.8)):
                shallow_angle = min(abs(slope), abs(other_slope))
                lower_seams = (shallow_angle >= 0.16 and below_only and other_below_only
                               and min(contrast, other_contrast) < 0.65)
                weak_seams = shallow_angle >= 0.25 and max(contrast, other_contrast) < 0.65
                if not (lower_seams or weak_seams):
                    risers.extend(((middle_row, slope, depth_break),
                                   (other_row, other_slope, other_depth_break)))
                    evidence = _StepEvidence.RISERS
                elif evidence is _StepEvidence.NONE:
                    evidence = _StepEvidence.AMBIGUOUS
    return evidence, risers


def _foreground_of_risers(risers, shape):
    """Keep the camera side of an isolated edge and reject an extended flight."""
    height, width = shape
    centers = np.unique([row for row, _, _ in risers])
    if np.ptp(centers) > 0.26 * height or np.count_nonzero(np.diff(centers) > 0.032 * height) >= 3:
        return None
    rows, cols = np.ogrid[:height, :width]
    nearest = np.maximum.reduce([row + slope * (cols - width / 2) for row, slope, _ in risers])
    return rows > nearest + 0.04 * height


class FloorDepthInfill:
    def __init__(self, config):
        self._settings = config["map"]
        self._proposer = GroundPlaneEstimator(config)
        self._right_image_margin = config["depth"]["block"] // 2
        self._verified_plane = None

    def fill(self, result, timestamp_s=None):
        """Fill current stereo, optionally using capture time to revalidate a recent plane."""
        if result.inferred_floor is not None:
            return result
        estimate = self._proposer.propose(result)
        guided = False
        if timestamp_s is not None and self._verified_plane is not None:
            previous_time, previous_normal, previous_height = self._verified_plane
            if not 0 <= timestamp_s - previous_time <= 0.25:
                self._verified_plane = None
            elif estimate is None and result.right_gray is not None:
                guided = True
                estimate = self._proposer.propose_from_prior(result, previous_normal, previous_height)
        if estimate is None:
            return result

        s = self._settings
        disparity = result.disparity
        height, width = disparity.shape
        rows, cols = np.ogrid[:height, :width]
        normal, camera_height, _ = estimate
        plane = np.append(normal, camera_height) @ result.Q
        if abs(plane[2]) < 1e-9:
            return result
        # A point on the plane satisfies plane @ [col, row, disparity, 1] == 0.
        disparity_plane = -plane[[0, 1, 3]] / plane[2]
        predicted = (disparity_plane[0] * cols + disparity_plane[1] * rows +
                     disparity_plane[2]).astype(np.float32)
        homogeneous_w = result.Q[3]
        w_at_zero_disparity = (homogeneous_w[0] * cols + homogeneous_w[1] * rows +
                               homogeneous_w[3])
        predicted_w = w_at_zero_disparity + homogeneous_w[2] * predicted
        z_row = result.Q[2]
        predicted_z = np.divide(
            z_row[0] * cols + z_row[1] * rows + z_row[2] * predicted + z_row[3],
            predicted_w, out=np.zeros_like(predicted), where=predicted_w > 1e-9)
        projectable = ((predicted > 0) & (predicted < result.max_disparity) &
                       (cols - predicted >= self._right_image_margin) &
                       (predicted_z >= s["floor_min_range_m"]))
        visible = (projectable & (rows >= int(height * s["floor_image_start_fraction"])) &
                   (predicted_z <= s["floor_max_range_m"]))

        measured_w = w_at_zero_disparity + homogeneous_w[2] * disparity
        residual = np.divide(
            plane[2] * (disparity - predicted), measured_w,
            out=np.full_like(disparity, np.inf),
            where=(disparity > 0) & (measured_w > 1e-9))
        solid = result.confidence == 2
        on_floor = np.abs(residual) <= s["floor_height_tol_m"]
        anchors = visible & solid & on_floor
        anchor_rows, anchor_cols = np.nonzero(anchors)
        if (len(anchor_rows) < s["floor_min_inliers"] or
                np.ptp(anchor_cols) < width / 4 or
                np.ptp(predicted_z[anchors]) < s["floor_prior_min_span_z_m"]):
            return result
        hull = cv2.convexHull(np.column_stack((anchor_cols, anchor_rows)).astype(np.int32))
        if cv2.contourArea(hull) < np.count_nonzero(visible) * 0.10:
            return result
        footprint = np.zeros(disparity.shape, np.uint8)
        cv2.fillConvexPoly(footprint, hull, 1)
        distance = cv2.distanceTransform((~anchors).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_3)

        # Give coherent off-plane measurements priority near a depth boundary.
        above_floor = solid & np.isfinite(residual) & (residual > s["obstacle_min_height_m"])
        below_floor = solid & (residual < -s["hole_min_below_m"])
        measured_floor = solid & on_floor
        steps, risers, coplanar_crossing = _step_evidence(
            result.gray, above_floor, below_floor, measured_floor)
        dense = result.right_gray is not None and np.mean(solid[visible]) < 0.90
        completion_range = s.get("floor_completion_max_range_m", 5.5)

        def complete(region, stereo_support, *, allow_partial=False):
            return floor_patch(result.gray, result.right_gray, predicted,
                               region & (predicted_z <= completion_range),
                               measured_floor, disparity,
                               above_floor & (residual > 0.20), below_floor,
                               minimum_stereo_support=stereo_support, allow_partial=allow_partial)

        minimum_stereo_support = None
        allow_partial = False
        if guided:
            minimum_stereo_support = (0.12, 0.55)
        elif steps is _StepEvidence.AMBIGUOUS:
            minimum_stereo_support = (0.075, 0.40)
            allow_partial = True
        if steps is _StepEvidence.RISERS:
            if timestamp_s is not None:
                self._verified_plane = None
            if not dense or guided:
                return result
            if coplanar_crossing:
                patch = complete(projectable, (0.075, 0.40))
                if np.any(patch):
                    return self._fill_pixels(result, predicted, patch & ~measured_floor)
            near = _foreground_of_risers(risers, disparity.shape)
            if near is None:
                return result
            support = anchors & near
            columns = np.nonzero(support)[1]
            if (len(columns) < 120 or np.ptp(columns) < 0.30 * width
                    or np.ptp(predicted_z[support]) < 0.48):
                return result
            projectable &= near
            minimum_stereo_support = (0.09, 0.43)
            allow_partial = not any(depth_break for _, _, depth_break in risers)
        if minimum_stereo_support is not None and not dense:
            return result
        if dense:
            patch = complete(projectable, minimum_stereo_support, allow_partial=allow_partial)
            # Only a directly fitted and verified patch can refresh the short-lived seed.
            if (timestamp_s is not None and steps is _StepEvidence.NONE
                    and not guided and np.mean(patch) >= 0.12):
                self._verified_plane = (timestamp_s, normal, camera_height)
            return self._fill_pixels(result, predicted, patch & ~measured_floor)

        conflict = (above_floor | below_floor).astype(np.uint8)
        conflict_density = cv2.boxFilter(conflict, cv2.CV_16U, (3, 3), normalize=False)
        blocked = cv2.dilate((conflict_density >= 6).astype(np.uint8), np.ones((3, 3), np.uint8))
        region = visible & (footprint != 0) & (distance <= 0.08 * min(height, width))
        infill = region & (blocked == 0) & ~solid & ~on_floor
        conflicting = region & solid & np.isfinite(residual) & ~on_floor
        # Continuous, well-measured surfaces rarely need a repeating-pattern test.
        region_pixels = np.count_nonzero(region)
        search_stripes = (np.count_nonzero(conflicting) >= 0.10 * region_pixels and
                          (np.count_nonzero(anchors & region) < 0.80 * region_pixels or
                           np.count_nonzero(region & below_floor) >= 0.10 * region_pixels))
        if search_stripes:
            stripes = floor_stripes(result.gray, disparity_plane, result.Q, normal, region,
                                    anchors, conflicting, above_floor, below_floor,
                                    s["floor_max_range_m"])
            if stripes is not None:
                infill |= region & stripes & ~on_floor
        return self._fill_pixels(result, predicted, infill)

    @staticmethod
    def _fill_pixels(result, predicted, infill):
        if not np.any(infill):
            return result
        filled_disparity = result.disparity.copy()
        filled_confidence = result.confidence.copy()
        filled_disparity[infill] = predicted[infill]
        filled_confidence[infill] = 1
        return replace(result, disparity=filled_disparity, confidence=filled_confidence,
                       inferred_floor=infill,
                       source_depth=result if np.any(infill & (result.confidence == 2)) else None)
