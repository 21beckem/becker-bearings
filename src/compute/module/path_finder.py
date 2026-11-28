"""Path-finder contracts and the default direct-line implementation."""

from dataclasses import dataclass
import math

import numpy as np

from .destination_selector import Destination
from .obstacle_map import ObstacleMap


@dataclass(frozen=True)
class PathPlan:
    """A candidate path from the current pose to a destination."""

    destination: Destination
    points: tuple[tuple[float, float], ...]
    valid: bool
    reason: str
    unknown_cells: int = 0


class StraightShotPathFinder:
    """Validate and return the direct line from pose to destination."""

    _ALLOW_UNKNOWN_BY_PROFILE = {
        "open_space": False,
        "apartment": True,
    }

    def find_path(self, obstacle_map, pose, destination, *, profile="apartment"):
        if not isinstance(destination, Destination):
            raise TypeError("destination must be a Destination")
        if pose is None or not getattr(pose, "tracking_ok", False):
            return PathPlan(destination, (), False, "tracking unavailable")

        points = self._points(obstacle_map, pose, destination)
        if obstacle_map is None:
            return PathPlan(destination, points, True, "straight shot")

        states = np.asarray(obstacle_map.state_grid())
        cell_m = float(obstacle_map.cell_m)
        near_m = float(obstacle_map.settings.get("min_range_m", 0.5))
        allow_unknown = self._ALLOW_UNKNOWN_BY_PROFILE.get(profile, True)
        unknown_cells = 0
        for x_m, z_m in points[1:]:
            if math.hypot(x_m - pose.x_m, z_m - pose.z_m) <= near_m:
                continue
            col = int(math.floor((x_m - obstacle_map.origin_x_m) / cell_m))
            row = int(math.floor((z_m - obstacle_map.origin_z_m) / cell_m))
            if not (0 <= row < states.shape[0] and 0 <= col < states.shape[1]):
                return PathPlan(destination, (), False, "path leaves the obstacle map")
            state = states[row, col]
            if state == ObstacleMap.FREE:
                continue
            if allow_unknown and state == ObstacleMap.UNKNOWN:
                unknown_cells += 1
                continue
            return PathPlan(
                destination, (), False,
                "straight path intersects known hazard",
                unknown_cells,
            )
        return PathPlan(destination, points, True, "straight shot", unknown_cells)

    @staticmethod
    def _points(obstacle_map, pose, destination):
        distance = math.hypot(
            destination.x_m - pose.x_m, destination.z_m - pose.z_m
        )
        cell_m = float(getattr(obstacle_map, "cell_m", 0.1))
        steps = max(1, int(math.ceil(distance / (cell_m * 0.75))))
        return tuple(
            (
                float(pose.x_m + fraction * (destination.x_m - pose.x_m)),
                float(pose.z_m + fraction * (destination.z_m - pose.z_m)),
            )
            for fraction in np.linspace(0.0, 1.0, steps + 1)
        )
