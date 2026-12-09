"""Cheap top-down diagnostic rendering, separate from map integration."""

import math

import cv2
import numpy as np

from .image_tools import ImageTools
from .obstacle_map import ObstacleMap
from .semantic_map import OBJECT_RULES
from .trace import ComputeTrace


MAP_STATE_PALETTE = np.array([[50, 50, 50], [65, 120, 55],
                              [40, 45, 230], [180, 40, 180],
                              [45, 95, 125]], np.uint8)


def display_grid_scale(grid):
    """Return the navigator display scale; values above one zoom out."""
    settings = getattr(grid, "settings", {}) or {}
    try:
        scale = float(settings.get("display_grid_scale", 1.0))
    except (TypeError, ValueError) as error:
        raise ValueError("map.display_grid_scale must be positive") from error
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("map.display_grid_scale must be positive")
    return scale


def _display_point(grid, x_m, z_m, pixels_per_cell, scale=1.0):
    current = (
        (float(x_m) - grid.origin_x_m) / grid.cell_m * pixels_per_cell,
        (grid.side - (float(z_m) - grid.origin_z_m) / grid.cell_m)
        * pixels_per_cell,
    )
    if scale == 1.0 or grid.pose is None:
        return current
    pose = _display_point(grid, grid.pose.x_m, grid.pose.z_m,
                          pixels_per_cell, 1.0)
    return tuple(
        pose_coordinate + (coordinate - pose_coordinate) / scale
        for coordinate, pose_coordinate in zip(current, pose)
    )


def _draw_semantic_map(image, grid, semantic_map, pixels_per_cell, scale):
    if semantic_map is None:
        return image
    view = getattr(semantic_map, "last_view", None)
    if view is not None and getattr(semantic_map, "show_cone", True):
        center = _display_point(
            grid, view.x_m, view.z_m, pixels_per_cell, scale
        )
        angles = np.linspace(
            view.yaw_rad - view.hfov_rad / 2,
            view.yaw_rad + view.hfov_rad / 2,
            32,
        )
        arc = [
            _display_point(
                grid,
                view.x_m + view.max_range_m * math.sin(angle),
                view.z_m + view.max_range_m * math.cos(angle),
                pixels_per_cell,
                scale,
            )
            for angle in angles
        ]
        cone = np.array([center, *arc], np.int32)
        overlay = image.copy()
        cv2.fillPoly(overlay, [cone], (90, 85, 40))
        image = cv2.addWeighted(overlay, 0.10, image, 0.90, 0)
        cv2.polylines(image, [cone], True, (150, 140, 65), 1, cv2.LINE_AA)

    for obj in getattr(semantic_map, "objects", ()):
        rule = OBJECT_RULES.get(obj.name)
        if rule is None:
            continue
        corners = np.array([
            _display_point(grid, x_m, z_m, pixels_per_cell, scale)
            for x_m, z_m in obj.corners()
        ], np.int32)
        if not np.any(
            (corners[:, 0] >= 0) & (corners[:, 0] < image.shape[1]) &
            (corners[:, 1] >= 0) & (corners[:, 1] < image.shape[0])
        ):
            continue
        color = rule.color_bgr
        overlay = image.copy()
        cv2.fillPoly(overlay, [corners], color)
        image = cv2.addWeighted(overlay, 0.18, image, 0.82, 0)
        cv2.polylines(image, [corners], True, color, 2, cv2.LINE_AA)
        center = tuple(np.round(corners.mean(axis=0)).astype(int))
        label = f"{obj.name} #{obj.object_id}"
        text_scale = float(getattr(semantic_map, "label_text_scale", 0.60))
        cv2.putText(image, label, (center[0] + 5, center[1] - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, text_scale, (12, 12, 12), 3,
                    cv2.LINE_AA)
        cv2.putText(image, label, (center[0] + 5, center[1] - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, text_scale, color, 1,
                    cv2.LINE_AA)
    return image


def render_map(grid, pixels_per_cell=3, fov_deg=46.0,
               display_grid_scale=1.0, semantic_map=None):
    """Return a BGR top-down image; forward world Z points toward image top."""
    states = grid.state_grid()
    image = np.flipud(MAP_STATE_PALETTE[states])
    # A walked footprint is useful context, but it is still UNKNOWN unless
    # solid floor was measured. Hatch it in a distinct color rather than
    # turning it into a navigation-free cell.
    traversed_unknown = (states == ObstacleMap.UNKNOWN) & grid.walked_path_mask()
    rows, cols = np.indices(states.shape)
    remembered_hatch = (states == ObstacleMap.REMEMBERED) & ((rows + cols) % 2 == 0)
    image[np.flipud(remembered_hatch)] = (50, 50, 50)
    hatch = traversed_unknown & ((rows + cols) % 3 != 0)
    image[np.flipud(hatch)] = (115, 100, 35)
    image = cv2.resize(image, None, fx=pixels_per_cell, fy=pixels_per_cell,
                       interpolation=cv2.INTER_NEAREST)
    if display_grid_scale != 1.0:
        if grid.pose is None:
            pose_x = image.shape[1] / 2.0
            pose_y = image.shape[0] / 2.0
        else:
            pose_x, pose_y = _display_point(
                grid, grid.pose.x_m, grid.pose.z_m, pixels_per_cell, 1.0
            )
        inverse_scale = 1.0 / display_grid_scale
        # Keep the output size fixed: the measured grid shrinks toward the
        # user and the newly exposed image edges are padded with unknown map.
        transform = np.array([
            [inverse_scale, 0.0,
             (1.0 - inverse_scale) * pose_x],
            [0.0, inverse_scale,
             (1.0 - inverse_scale) * pose_y],
        ], np.float32)
        image = cv2.warpAffine(
            image, transform, (image.shape[1], image.shape[0]),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=tuple(int(value) for value in MAP_STATE_PALETTE[ObstacleMap.UNKNOWN]),
        )
    if grid.pose is not None:
        x, y = _display_point(
            grid, grid.pose.x_m, grid.pose.z_m, pixels_per_cell,
            display_grid_scale,
        )
        x, y = int(round(x)), int(round(y))
        length = int(round(0.7 / grid.cell_m * pixels_per_cell /
                           display_grid_scale))
        color = (255, 255, 255) if grid.tracking_ok else (0, 180, 255)
        cv2.circle(image, (x, y), max(3, pixels_per_cell), color, -1)
        for offset in (-fov_deg / 2, 0, fov_deg / 2):
            angle = grid.pose.yaw_rad + math.radians(offset)
            end = (int(round(x + length * math.sin(angle))),
                   int(round(y - length * math.cos(angle))))
            cv2.line(image, (x, y), end, color, 1, cv2.LINE_AA)
    image = _draw_semantic_map(
        image, grid, semantic_map, pixels_per_cell, display_grid_scale
    )
    cv2.putText(image, "green: floor  teal: walked  amber: remembered",
                (5, image.shape[0] - 8), cv2.FONT_HERSHEY_SIMPLEX,
                0.32 * pixels_per_cell / 3, (240, 240, 240), 1, cv2.LINE_AA)
    return image


def render_finger_rays(grid, analysis, pixels_per_cell=3, semantic_map=None):
    """Render the four Finger Rays sectors over the top-down map."""
    image = render_map(
        grid, pixels_per_cell=pixels_per_cell, fov_deg=analysis.hfov_deg,
        semantic_map=semantic_map,
    )
    if grid.pose is None:
        cv2.putText(image, "waiting for pose", (8, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 255), 1,
                    cv2.LINE_AA)
        return image

    def point_at(distance_m, angle_deg):
        angle = grid.pose.yaw_rad + math.radians(angle_deg)
        x = grid.pose.x_m + distance_m * math.sin(angle)
        z = grid.pose.z_m + distance_m * math.cos(angle)
        return (int(round((x - grid.origin_x_m) / grid.cell_m * pixels_per_cell)),
                int(round((grid.side - (z - grid.origin_z_m) / grid.cell_m)
                          * pixels_per_cell)))

    center = point_at(0.0, 0.0)
    overlay = image.copy()
    for sector in analysis.sectors:
        angles = np.linspace(sector.start_deg, sector.end_deg, 25)
        polygon = np.array([center] + [point_at(analysis.max_range_m, angle)
                                       for angle in angles], np.int32)
        if sector.nearest_distance_m is None:
            color = (75, 75, 75)
        elif sector.source == "current":
            color = (35, 135, 215)
        else:
            color = (145, 65, 180)
        cv2.fillPoly(overlay, [polygon], color)
    image = cv2.addWeighted(overlay, 0.28, image, 0.72, 0)

    # Sector boundaries make the display a set of pie slices, not four
    # centerline rays.
    for sector in analysis.sectors:
        for angle in (sector.start_deg,):
            cv2.line(image, center, point_at(analysis.max_range_m, angle),
                     (235, 235, 235), 1, cv2.LINE_AA)
    cv2.line(image, center, point_at(analysis.max_range_m,
                                     analysis.sectors[-1].end_deg),
             (235, 235, 235), 1, cv2.LINE_AA)

    # One tick arc per boundary between tactile distance levels. These are
    # deliberately non-uniform when the lens uses progressive distance gaps.
    boundaries = analysis.distance_boundaries_m
    if not boundaries:
        span = analysis.max_range_m - analysis.min_range_m
        boundaries = tuple(
            analysis.min_range_m + span * index / analysis.slot_count
            for index in range(1, analysis.slot_count)
        )
    for distance in boundaries:
        arc = np.array([
            point_at(distance, angle)
            for angle in np.linspace(analysis.sectors[0].start_deg,
                                     analysis.sectors[-1].end_deg, 80)
        ], np.int32)
        cv2.polylines(image, [arc], False, (250, 220, 90), 1, cv2.LINE_AA)
        for sector in analysis.sectors:
            angle = sector.center_deg
            inner = point_at(max(0.0, distance - 0.035), angle)
            outer = point_at(distance + 0.035, angle)
            cv2.line(image, inner, outer, (255, 255, 255), 2, cv2.LINE_AA)

    for sector in analysis.sectors:
        distance = sector.nearest_distance_m
        if distance is None:
            continue
        marker = point_at(distance, sector.center_deg)
        cv2.circle(image, marker, max(3, pixels_per_cell), (0, 255, 255), -1)
        cv2.putText(image, f"{distance:.1f}m", (marker[0] + 4, marker[1] - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1,
                    cv2.LINE_AA)

    status = "tracking" if analysis.tracking_ok else "tracking lost"
    cv2.putText(image, f"{analysis.slot_count} levels | {status}", (8, 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (240, 240, 240), 1,
                cv2.LINE_AA)
    return image


def render_best_guess_navigator(grid, selection, pixels_per_cell=3,
                                semantic_map=None):
    """Render the selected destination without implying a generated path."""
    scale = display_grid_scale(grid)
    image = render_map(
        grid, pixels_per_cell=pixels_per_cell,
        display_grid_scale=scale,
        semantic_map=semantic_map,
    )
    destination = getattr(selection, "destination", None)
    if grid.pose is None:
        return image

    def point_at(x_m, z_m):
        point = _display_point(
            grid, x_m, z_m, pixels_per_cell, scale
        )
        return tuple(int(round(value)) for value in point)

    center = point_at(grid.pose.x_m, grid.pose.z_m)
    if destination is None:
        label = "all clear | keep walking" if getattr(
            selection, "clear_ahead", False
        ) else "no destination"
        cv2.putText(image, label, (8, 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 220, 255), 1,
                    cv2.LINE_AA)
        return image

    path = getattr(selection, "path", None)
    if path is not None and not path.valid:
        cv2.putText(image, "no path", (8, 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 220, 255), 1,
                    cv2.LINE_AA)
        return image

    points = path.points if path is not None else (
        (grid.pose.x_m, grid.pose.z_m),
        (destination.x_m, destination.z_m),
    )
    image_points = np.array([point_at(x_m, z_m) for x_m, z_m in points], np.int32)
    goal = tuple(image_points[-1])
    cv2.polylines(image, [image_points], False, (0, 220, 255), 2, cv2.LINE_AA)
    cv2.circle(image, goal, max(5, pixels_per_cell + 2), (0, 220, 255), 2)
    cv2.drawMarker(image, goal, (0, 255, 255), cv2.MARKER_STAR, 12, 2)
    label = ("clicked destination" if getattr(selection, "destination_mode", "")
             == "click" else "best guess")
    cv2.putText(image, label, (goal[0] + 6, goal[1] - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1,
                cv2.LINE_AA)
    return image


class MapWindow:
    """Companion OpenCV window; does not alter DepthWindow's API."""

    def __init__(self, name="Obstacle map | green: floor | amber: remembered"):
        self.name = name
        self.is_open = False

    def __enter__(self):
        cv2.namedWindow(self.name, cv2.WINDOW_NORMAL)
        self.is_open = True
        return self

    def update(self, result, grid, trace: ComputeTrace | None = None):
        if not self.is_open:
            return
        depth_image = ImageTools.depth_image(result, trace=trace)
        fov_deg = math.degrees(2 * math.atan(result.gray.shape[1] / (2 * result.Q[2, 3])))
        map_image = render_map(grid, pixels_per_cell=2, fov_deg=fov_deg)
        map_image = cv2.resize(map_image, (depth_image.shape[0], depth_image.shape[0]),
                               interpolation=cv2.INTER_NEAREST)
        cv2.imshow(self.name, np.hstack((depth_image, map_image)))
        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord("q")):
            self.close()
            return
        try:
            visible = cv2.getWindowProperty(self.name, cv2.WND_PROP_VISIBLE)
        except cv2.error:
            visible = 0
        if visible < 1:
            self.close()

    def close(self):
        if self.is_open:
            self.is_open = False
            try:
                cv2.destroyWindow(self.name)
            except cv2.error:
                pass

    def __exit__(self, *_):
        self.close()
