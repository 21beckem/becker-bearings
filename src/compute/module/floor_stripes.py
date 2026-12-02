"""Detect repeated stereo streaks on the proposed floor surface."""

import cv2
import numpy as np

from .map_geometry import gravity_rotation


_PIXELS_PER_METRE = 60


def _lines_with_texture(lines, gray):
    """Require a visible edge along the measured streak."""
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    offsets = np.arange(-6, 7)[:, None, None]
    height, width = gray.shape
    matches = []
    for start, end in lines:
        delta = end - start
        length = np.linalg.norm(delta)
        tangent = delta / length
        perpendicular = np.array([-tangent[1], tangent[0]])
        samples = np.linspace(start, end, round(length) + 1) + offsets * perpendicular
        cols, rows = np.moveaxis(np.rint(samples).astype(np.int32), -1, 0)
        inside = (rows >= 0) & (rows < height) & (cols >= 0) & (cols < width)
        coords = rows.clip(0, height - 1), cols.clip(0, width - 1)
        dx, dy = gx[coords], gy[coords]
        across = np.abs(perpendicular[0] * dx + perpendicular[1] * dy)
        along = np.abs(tangent[0] * dx + tangent[1] * dy)
        edge = inside & (across >= 23) & (across >= 1.4 * along)
        if edge.mean(axis=1).max() >= 0.30:
            matches.append((start, end))
    return np.asarray(matches, dtype=np.int32).reshape(-1, 2, 2)


def _repeating_lines(lines):
    """Select line segments that form runs of at least three regularly spaced stripes."""
    start = lines[:, 0]
    delta = lines[:, 1] - start
    angle = np.arctan2(delta[:, 1], delta[:, 0])
    center = start + delta * 0.5
    selected = np.zeros(len(lines), bool)
    min_spacing = 0.09 * _PIXELS_PER_METRE
    max_spacing = 0.55 * _PIXELS_PER_METRE
    for theta in np.deg2rad(np.arange(0, 180, 10)):
        angle_error = (angle - theta + np.pi / 2) % np.pi - np.pi / 2
        candidates = np.flatnonzero(np.abs(angle_error) <= np.deg2rad(8))
        if len(candidates) < 3:
            continue
        rho = center[candidates] @ np.array([-np.sin(theta), np.cos(theta)])
        order = np.argsort(rho)
        rho, candidates = rho[order], candidates[order]
        spacing = rho[None, :] - rho[:, None]
        left, middle = np.nonzero((spacing >= min_spacing) & (spacing <= max_spacing))
        gap = spacing[left, middle]
        tolerance = np.maximum(2, 0.24 * gap)
        expected = rho[middle] + gap
        lower = np.maximum(expected - tolerance, rho[middle] + min_spacing)
        upper = np.minimum(expected + tolerance, rho[middle] + max_spacing)
        right = np.searchsorted(rho, lower)
        matches = (right < len(rho)) & (rho[right.clip(max=len(rho) - 1)] <= upper)
        selected[candidates[np.concatenate((left[matches], middle[matches], right[matches]))]] = True
    return lines[selected]


def _line_corridors(lines, anchors):
    """Mark the parts of each stripe bounded by measured floor on both sides."""
    support = cv2.dilate(anchors, np.ones((3, 3), np.uint8)) != 0
    corridor = np.zeros_like(anchors)
    distances = np.arange(0.05 * _PIXELS_PER_METRE, 0.22 * _PIXELS_PER_METRE)
    stripe_width = np.arange(-0.05 * _PIXELS_PER_METRE, 0.05 * _PIXELS_PER_METRE + 1)
    height, width = support.shape
    for start, end in lines:
        direction = end - start
        length = np.linalg.norm(direction)
        perpendicular = np.array([-direction[1], direction[0]]) / length
        samples = np.linspace(start, end, round(length) + 1)
        offsets = distances[:, None, None] * perpendicular
        sides = np.stack((samples + offsets, samples - offsets))
        cols, rows = np.moveaxis(np.rint(sides).astype(np.int32), -1, 0)
        inside = (rows >= 0) & (rows < height) & (cols >= 0) & (cols < width)
        supported = inside & support[rows.clip(0, height - 1), cols.clip(0, width - 1)]
        bracketed = supported.any(axis=1).all(axis=0)
        band = samples[bracketed] + stripe_width[:, None, None] * perpendicular
        cols, rows = np.moveaxis(np.rint(band).astype(np.int32), -1, 0)
        inside = (rows >= 0) & (rows < height) & (cols >= 0) & (cols < width)
        corridor[rows[inside], cols[inside]] = 1
    return corridor


def floor_stripes(gray, disparity_plane, q, normal, region, anchors, conflicts,
                  raised, sunken, range_m):
    """Find stripe corridors in camera pixels after checking repetition on the floor plane."""
    pixels_per_metre = _PIXELS_PER_METRE
    width, height = round(2 * range_m * pixels_per_metre), round(1.4 * range_m * pixels_per_metre)
    # Substitute the affine floor disparity into Q, then use ground X/Z (in metres).
    image_to_disparity = np.array([[1, 0, 0], [0, 1, 0], disparity_plane, [0, 0, 1]])
    xyz_w = q @ image_to_disparity
    floor_x, floor_z = gravity_rotation(normal)[[0, 2]] @ xyz_w[:3]
    w = xyz_w[3]
    transform = np.stack((pixels_per_metre * floor_x + (width / 2) * w,
                          pixels_per_metre * floor_z, w))

    projected = cv2.warpPerspective(
        (conflicts & region).astype(np.uint8), transform, (width, height), flags=cv2.INTER_NEAREST)
    minimum_length = round(0.19 * pixels_per_metre)
    lines = cv2.HoughLinesP(projected, 1, np.pi / 90, minimum_length,
                           minLineLength=minimum_length, maxLineGap=round(0.055 * pixels_per_metre))
    if lines is None or len(lines) < 3:
        return None
    projected_gray = cv2.warpPerspective(gray, transform, (width, height))
    repeated = _repeating_lines(_lines_with_texture(lines.reshape(-1, 2, 2), projected_gray))
    if not len(repeated):
        return None
    observed_floor = cv2.warpPerspective(
        anchors.astype(np.uint8), transform, (width, height), flags=cv2.INTER_NEAREST)
    corridors = _line_corridors(repeated, observed_floor)

    # Protect the full footprint of wider raised or sunken surfaces where lines cross them.
    for obstacle, diameter in ((raised, 0.10), (sunken, 0.16)):
        size = 2 * round(diameter * pixels_per_metre / 2) + 1
        footprint = cv2.warpPerspective(
            (obstacle & region).astype(np.uint8), transform, (width, height), flags=cv2.INTER_NEAREST)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
        coherent = cv2.morphologyEx(footprint, cv2.MORPH_OPEN, kernel)
        corridors[cv2.dilate(coherent, np.ones((5, 5), np.uint8)) != 0] = 0

    return cv2.warpPerspective(corridors, transform, region.shape[::-1],
                               flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP) != 0
