"""Validation and geometry loading for the tactile grip SVG."""

from pathlib import Path
import xml.etree.ElementTree as ElementTree


GRIP_ROTATIONS = (0, 90, 180, 270)


def grip_transform_coefficients(rotation=0, flip_horizontal=False,
                                flip_vertical=False):
    """Return the 2D matrix for a screen grip transform.

    Rotation is clockwise in screen coordinates. Horizontal and vertical
    flips are applied after rotation in the displayed orientation.
    """
    if rotation not in GRIP_ROTATIONS:
        raise ValueError("rotation must be one of 0, 90, 180, or 270")
    if rotation == 0:
        a, b, c, d = 1, 0, 0, 1
    elif rotation == 90:
        a, b, c, d = 0, -1, 1, 0
    elif rotation == 180:
        a, b, c, d = -1, 0, 0, -1
    else:
        a, b, c, d = 0, 1, -1, 0
    if flip_horizontal:
        a, b = -a, -b
    if flip_vertical:
        c, d = -c, -d
    return a, b, c, d


def transform_grip_point(point, center, rotation=0, flip_horizontal=False,
                         flip_vertical=False):
    """Transform one point around ``center`` using grip orientation options."""
    a, b, c, d = grip_transform_coefficients(
        rotation, flip_horizontal, flip_vertical
    )
    x = float(point[0]) - float(center[0])
    y = float(point[1]) - float(center[1])
    return (
        float(center[0]) + a * x + b * y,
        float(center[1]) + c * x + d * y,
    )


def oriented_grip_dimensions(width, height, rotation=0):
    """Return the displayed width and height after a cardinal rotation."""
    if rotation not in GRIP_ROTATIONS:
        raise ValueError("rotation must be one of 0, 90, 180, or 270")
    if rotation in (90, 270):
        return float(height), float(width)
    return float(width), float(height)


def read_grip_points(svg_path):
    """Return point coordinates in the required point-00..point-19 order."""
    root = ElementTree.parse(Path(svg_path)).getroot()
    points = {}
    for element in root.iter():
        point_id = element.attrib.get("id", "")
        if point_id.startswith("point-"):
            if "cx" not in element.attrib or "cy" not in element.attrib:
                raise ValueError(f"SVG point {point_id} must have cx and cy")
            points[point_id] = (float(element.attrib["cx"]), float(element.attrib["cy"]))
    expected = {f"point-{index:02d}" for index in range(20)}
    if set(points) != expected:
        missing = sorted(expected - set(points))
        extra = sorted(set(points) - expected)
        raise ValueError(f"SVG point IDs mismatch; missing={missing}, extra={extra}")
    return tuple(points[f"point-{index:02d}"] for index in range(20))
