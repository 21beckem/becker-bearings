"""Complete connected floor patches using the plane's alignment in both stereo images."""

import cv2
import numpy as np


def _crosswise_depth_breaks(conflicting):
    """Detect repeated, wide breaks in stereo support, such as stair risers."""
    height, width = conflicting.shape
    band = max(2, round(0.04 * height))
    length = max(16, round(0.28 * width))
    lines = cv2.HoughLinesP(conflicting.astype(np.uint8), 1, np.pi / 180, length // 3,
                           minLineLength=length, maxLineGap=max(3, width // 25))
    if lines is None:
        return False
    x0, y0, x1, y1 = lines.reshape(-1, 4).T
    dx, dy = x1 - x0, y1 - y0
    crosswise = (np.abs(dx) >= length) & (np.abs(dy) <= 0.20 * np.abs(dx))
    slopes = dy[crosswise] / dx[crosswise]
    centers = y0[crosswise] + slopes * (width / 2 - x0[crosswise])
    for middle, slope in zip(centers, slopes):
        distances = (centers - middle)[np.abs(slopes - slope) <= 0.09]
        if (np.any((distances <= -band) & (distances >= -4 * band)) and
                np.any((distances >= band) & (distances <= 4 * band))):
            return True
    return False


def _raised_regions(gray, floor, raised):
    """Extend measured vertical surfaces to the surrounding image edges."""
    height, width = gray.shape
    kernel = np.ones((max(5, round(0.07 * height)), 3), np.uint8)
    wall_seeds = cv2.morphologyEx(raised.astype(np.uint8), cv2.MORPH_OPEN, kernel) != 0
    if np.count_nonzero(wall_seeds) < 0.004 * gray.size or not np.any(floor):
        return wall_seeds

    image = cv2.cvtColor(cv2.GaussianBlur(gray, (3, 3), 0), cv2.COLOR_GRAY2BGR)
    segments = np.zeros(gray.shape, np.int32)
    segments[floor] = 1
    segments[wall_seeds] = 2
    cv2.watershed(image, segments)

    # Use a coarse graph cut to avoid running the segmentation at camera resolution.
    labels = np.full(gray.shape, cv2.GC_PR_BGD, np.uint8)
    labels[segments == 2] = cv2.GC_PR_FGD
    labels[floor] = cv2.GC_BGD
    labels[wall_seeds] = cv2.GC_FGD
    size = (max(1, width // 5), max(1, height // 5))
    coarse = cv2.resize(labels, size, interpolation=cv2.INTER_NEAREST)
    if np.any(coarse == cv2.GC_FGD) and np.any(coarse == cv2.GC_BGD):
        cv2.grabCut(cv2.resize(image, size, interpolation=cv2.INTER_AREA),
                    coarse, None, None, None, 1, cv2.GC_INIT_WITH_MASK)
        labels = cv2.resize(coarse, (width, height), interpolation=cv2.INTER_NEAREST)
    obstruction = (labels == cv2.GC_FGD) | (labels == cv2.GC_PR_FGD) | wall_seeds
    _, components = cv2.connectedComponents((obstruction & ~floor).astype(np.uint8))
    supported = np.unique(components[wall_seeds])
    wall = (components != 0) & np.isin(components, supported)
    if not np.any(wall):
        return wall
    # A wall corner can contain a shallow gap in stereo support. Close it within
    # the wall's own outline, while retaining measured floor at its foot.
    contours, _ = cv2.findContours(wall.astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    hull = np.zeros(gray.shape, np.uint8)
    for contour in contours:
        if cv2.contourArea(contour) >= 0.002 * gray.size:
            cv2.fillConvexPoly(hull, cv2.convexHull(contour), 1)
    distance = cv2.distanceTransform((~wall).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_3)
    return wall | ((hull != 0) & (distance <= 0.067 * height) & ~floor)


def _has_slanted_risers(gray):
    """Catch a flight viewed obliquely, with repeated strong, overlapping edges."""
    height, width = gray.shape
    length = max(16, width // 4)
    edges = cv2.Canny(gray, 25, 65)
    edges[:height // 3] = 0
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, length // 3,
                           minLineLength=length, maxLineGap=max(3, width // 32))
    if lines is None:
        return False
    transitions = []
    band = max(1, round(0.026 * height))
    offsets = np.arange(2, band + 2)[:, None]
    for x0, y0, x1, y1 in lines.reshape(-1, 4).tolist():
        if x0 > x1:
            x0, y0, x1, y1 = x1, y1, x0, y0
        if x1 - x0 < length:
            continue
        slope = (y1 - y0) / (x1 - x0)
        if not 0.23 <= abs(slope) <= 0.66:
            continue
        cols = np.arange(x0, x1 + 1)
        rows = np.rint(y0 + slope * (cols - x0)).astype(np.int32)
        upper = gray[(rows - offsets).clip(0, height - 1), cols].mean(axis=0)
        lower = gray[(rows + offsets).clip(0, height - 1), cols].mean(axis=0)
        jump = upper - lower
        if max(np.mean(jump > 12), np.mean(jump < -12)) < 0.78:
            continue
        middle = y0 + slope * (width / 2 - x0)
        transitions.append((middle, slope, x0, x1))
    for middle, slope, x0, x1 in transitions:
        aligned = [edge for edge in transitions if abs(edge[1] - slope) <= 0.10]
        upper = [edge for edge in aligned if band <= middle - edge[0] <= 0.15 * height]
        lower = [edge for edge in aligned if band <= edge[0] - middle <= 0.15 * height]
        for first in upper:
            for last in lower:
                overlap = min(x1, first[3], last[3]) - max(x0, first[2], last[2])
                if overlap >= 0.15 * width:
                    return True
    return False


def _supported_foreground(extent, visible, strong_floor, local_support, conflicting,
                          measured_floor, min_direct, min_local):
    """Keep near-side columns with stereo agreement and measured floor at both ends."""
    height, width = extent.shape
    # Keep extra distance from the suspected edge for a partially verified patch.
    margin = max(1, round(0.06 * height))
    near = np.zeros_like(extent)
    near[margin:] = extent[margin:] & visible[:-margin]
    span = 2 * max(1, round(0.18 * width)) + 1
    window = np.ones(span, np.int32)
    samples, direct, supported, opposing = [
        np.convolve((near & mask).sum(axis=0), window, mode="same")
        for mask in (extent, strong_floor, local_support > 0.05, conflicting)]
    verified = ((samples >= 0.10 * np.count_nonzero(extent)) & (direct >= min_direct * samples)
                & (supported >= min_local * samples) & (opposing <= 0.10 * samples))
    if np.count_nonzero(verified) < 0.25 * width:
        return np.zeros_like(extent)
    measured = (measured_floor & near & ~conflicting).astype(np.uint8)
    solid = cv2.boxFilter(measured, cv2.CV_16U, (17, 9), normalize=False) >= 12
    bracketed = np.maximum.accumulate(solid, axis=0) & np.maximum.accumulate(
        solid[::-1], axis=0)[::-1]
    verified_area = near & verified[None, :]
    # Join thin gaps between adjacent measured columns inside the verified area.
    close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 7))
    joined = cv2.morphologyEx((bracketed & verified_area).astype(np.uint8),
                             cv2.MORPH_CLOSE, close) != 0
    return verified_area & joined


def floor_patch(left, right, predicted, visible, measured_floor, disparity=None,
                raised=None, sunken=None, *, minimum_stereo_support=None, allow_partial=False):
    """Find textured support, close the gaps it encloses, and clip competing depth."""
    gray = left
    left = left.astype(np.float32)
    right = right.astype(np.float32)
    left_detail = left - cv2.GaussianBlur(left, (9, 9), 0)
    right_detail = right - cv2.GaussianBlur(right, (9, 9), 0)
    texture = cv2.blur(np.abs(left_detail), (9, 9))
    right_channels = np.stack((right, right_detail), axis=-1)
    ys, xs = np.indices(predicted.shape, dtype=np.float32)
    right_x = xs - predicted

    def matching_cost(offset):
        matched = cv2.remap(right_channels, right_x - offset, ys, cv2.INTER_LINEAR)
        intensity = np.abs(left - matched[:, :, 0])
        detail = np.abs(left_detail - matched[:, :, 1])
        return cv2.blur(detail + 0.16 * intensity, (9, 9))

    ground = np.minimum.reduce([matching_cost(offset) for offset in (0, -1, 1)])
    alternative = np.minimum.reduce([matching_cost(offset) for offset in (-4, 4, -8, 8, -16, 16)])
    confirmed = (visible & (texture > 1.3) & (ground < 2.4 + 0.20 * texture) &
                 (ground <= alternative + 0.25))
    conflicting = (visible & (texture > 1.7) & (ground > 3 + 0.35 * texture) &
                   (ground > alternative + 1.1))
    if _crosswise_depth_breaks(conflicting) or _has_slanted_risers(gray):
        return np.zeros_like(visible)
    if disparity is not None:
        # A wider off-plane surface with a better stereo match can interrupt the floor.
        measured_cost = matching_cost(disparity - predicted)
        better_at_measured_depth = measured_cost + 0.8 < ground
        # Repeated seams can match at a lower disparity in narrow bands. Require broader
        # support below the plane while keeping narrow raised objects eligible for clipping.
        for candidate, size in ((raised, 7), (sunken, 17)):
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
            support = (candidate & better_at_measured_depth).astype(np.uint8)
            coherent = cv2.morphologyEx(support, cv2.MORPH_OPEN, kernel)
            conflicting |= cv2.dilate(coherent, np.ones((5, 5), np.uint8)) != 0
        conflicting |= _raised_regions(gray, measured_floor, raised)
    anchors = (confirmed | measured_floor) & visible & ~conflicting

    diameter = 2 * max(1, round(0.055 * left.shape[0])) + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (diameter, diameter))
    connected = cv2.morphologyEx(anchors.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(connected, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    envelope = np.zeros_like(connected)
    for contour in contours:
        if cv2.contourArea(contour) >= 0.0065 * left.size:
            cv2.fillConvexPoly(envelope, cv2.convexHull(contour), 1)
    # Clip the envelope to the range actually reached by nearby columns of floor evidence.
    width = 2 * max(1, round(0.035 * left.shape[1])) + 1
    support = cv2.dilate(anchors.astype(np.uint8), np.ones((1, width), np.uint8)) != 0
    bracketed = np.maximum.accumulate(support, axis=0) & np.maximum.accumulate(
        support[::-1], axis=0)[::-1]
    extent = visible & (envelope != 0) & bracketed
    if minimum_stereo_support is not None:
        # A nearly horizontal edge can align at several disparities. Require
        # texture that varies along the epipolar line and prefers the floor.
        x_texture = cv2.blur(np.abs(cv2.Sobel(left, cv2.CV_32F, 1, 0)), (9, 9))
        strong_floor = confirmed & (x_texture > 5) & (alternative - ground >= 0.60)
        local_support = cv2.blur(strong_floor.astype(np.float32), (27, 27))
        min_direct, min_local = minimum_stereo_support
        if not np.any(extent):
            return extent
        if (np.mean(strong_floor[extent]) < min_direct
                or np.mean(local_support[extent] > 0.05) < min_local
                or np.mean(conflicting[extent]) > 0.13):
            if not allow_partial:
                return np.zeros_like(visible)
            extent = _supported_foreground(extent, visible, strong_floor, local_support,
                                           conflicting, measured_floor, min_direct, min_local)
    return extent & ~conflicting
