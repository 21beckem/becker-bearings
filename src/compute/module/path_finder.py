"""Path-finder contracts and local 2D map path-finder implementations."""

from dataclasses import dataclass
import heapq
import math

import cv2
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


class LocalPathFinder:
    """Find a short path through the local obstacle map.

    This is deliberately a small, self-contained path-finder.  It uses only
    the map's 2D state grid and the current pose; it has no GPS, route data, or
    other source of world information.  UNKNOWN cells are traversable because
    the map is sparse and an unseen cell is not evidence of an obstacle.
    """

    _BLOCKING_STATES = frozenset((
        ObstacleMap.OBSTACLE,
        ObstacleMap.DANGER,
        ObstacleMap.REMEMBERED,
    ))
    _MOVES = (
        (-1, 0, 1.0),
        (1, 0, 1.0),
        (0, -1, 1.0),
        (0, 1, 1.0),
        (-1, -1, math.sqrt(2.0)),
        (-1, 1, math.sqrt(2.0)),
        (1, -1, math.sqrt(2.0)),
        (1, 1, math.sqrt(2.0)),
    )
    # Route length remains the primary objective.  This soft cost makes a
    # small, nearby detour preferable to scraping along a known hazard without
    # forcing the planner to take a dramatically longer route.
    _CLEARANCE_RADIUS_M = 0.45
    _CLEARANCE_WEIGHT = 1.75

    def find_path(self, obstacle_map, pose, destination, *, profile="apartment"):
        """Return an A* path around known hazards in the local 2D map.

        ``profile`` is accepted for path-finder interchangeability with the
        former straight-shot implementation.  It intentionally has no effect:
        every profile treats UNKNOWN cells as safe.
        """
        del profile
        if not isinstance(destination, Destination):
            raise TypeError("destination must be a Destination")
        if pose is None or not getattr(pose, "tracking_ok", False):
            return PathPlan(destination, (), False, "tracking unavailable")
        if obstacle_map is None:
            points = StraightShotPathFinder._points(None, pose, destination)
            return PathPlan(destination, points, True, "local path without map")

        states = np.asarray(obstacle_map.state_grid())
        if states.ndim != 2 or not states.size:
            return PathPlan(destination, (), False, "obstacle map is empty")
        cell_m = float(obstacle_map.cell_m)
        if cell_m <= 0:
            raise ValueError("obstacle_map.cell_m must be positive")

        start = self._cell_for_point(obstacle_map, pose.x_m, pose.z_m)
        goal = self._cell_for_point(obstacle_map, destination.x_m, destination.z_m)
        if not self._in_bounds(start, states.shape):
            return PathPlan(destination, (), False, "pose is outside the obstacle map")
        if not self._in_bounds(goal, states.shape):
            return PathPlan(
                destination, (), False, "destination is outside the obstacle map"
            )
        if self._blocked(states, goal):
            return PathPlan(destination, (), False, "destination is a known hazard")

        clearance_m = self._clearance_map(states, cell_m)
        cells = self._a_star(states, start, goal, clearance_m)
        if cells is None:
            return PathPlan(destination, (), False, "no local path")

        points = [
            (float(pose.x_m), float(pose.z_m)),
            *(
                self._point_for_cell(obstacle_map, row, col)
                for row, col in cells[1:-1]
            ),
            (float(destination.x_m), float(destination.z_m)),
        ]
        unknown_cells = sum(
            states[row, col] == ObstacleMap.UNKNOWN for row, col in cells
        )
        return PathPlan(
            destination,
            tuple(points),
            True,
            "local path",
            int(unknown_cells),
        )

    def _a_star(self, states, start, goal, clearance_m):
        """Return grid cells from start to goal, or None when unreachable."""
        open_cells = []
        heapq.heappush(open_cells, (self._heuristic(start, goal), 0.0, *start))
        costs = {start: 0.0}
        came_from = {}

        while open_cells:
            _, cost, row, col = heapq.heappop(open_cells)
            current = (row, col)
            if cost > costs.get(current, float("inf")):
                continue
            if current == goal:
                return self._reconstruct(came_from, current)

            for row_delta, col_delta, move_cost in self._MOVES:
                neighbor = (row + row_delta, col + col_delta)
                if not self._in_bounds(neighbor, states.shape):
                    continue
                if self._blocked(states, neighbor):
                    continue
                # Do not squeeze diagonally through the corner of two hazards.
                if row_delta and col_delta:
                    if (self._blocked(states, (row + row_delta, col)) or
                            self._blocked(states, (row, col + col_delta))):
                        continue
                # The destination itself is fixed by the selector, so do not
                # penalize its clearance.  Penalizing the cells leading to it
                # still keeps the approach as open as the local map allows.
                clearance_cost = 1.0 if neighbor == goal else self._clearance_cost(
                    clearance_m[neighbor]
                )
                new_cost = cost + move_cost * clearance_cost
                if new_cost >= costs.get(neighbor, float("inf")):
                    continue
                costs[neighbor] = new_cost
                came_from[neighbor] = current
                priority = new_cost + self._heuristic(neighbor, goal)
                heapq.heappush(
                    open_cells,
                    (priority, new_cost, neighbor[0], neighbor[1]),
                )
        return None

    @classmethod
    def _clearance_cost(cls, clearance_m):
        proximity = max(
            0.0,
            1.0 - float(clearance_m) / cls._CLEARANCE_RADIUS_M,
        )
        return 1.0 + cls._CLEARANCE_WEIGHT * proximity * proximity

    @classmethod
    def _clearance_map(cls, states, cell_m):
        blocked = np.isin(states, tuple(cls._BLOCKING_STATES))
        if not np.any(blocked):
            return np.full(states.shape, np.inf, np.float32)
        return cv2.distanceTransform(
            (~blocked).astype(np.uint8), cv2.DIST_L2, 3
        ) * float(cell_m)

    @staticmethod
    def _reconstruct(came_from, current):
        cells = [current]
        while current in came_from:
            current = came_from[current]
            cells.append(current)
        cells.reverse()
        return cells

    @staticmethod
    def _heuristic(cell, goal):
        row_delta = abs(cell[0] - goal[0])
        col_delta = abs(cell[1] - goal[1])
        diagonal = min(row_delta, col_delta)
        straight = max(row_delta, col_delta) - diagonal
        return diagonal * math.sqrt(2.0) + straight

    @classmethod
    def _blocked(cls, states, cell):
        return states[cell] in cls._BLOCKING_STATES

    @staticmethod
    def _in_bounds(cell, shape):
        return 0 <= cell[0] < shape[0] and 0 <= cell[1] < shape[1]

    @staticmethod
    def _cell_for_point(obstacle_map, x_m, z_m):
        return (
            int(math.floor((z_m - obstacle_map.origin_z_m) / obstacle_map.cell_m)),
            int(math.floor((x_m - obstacle_map.origin_x_m) / obstacle_map.cell_m)),
        )

    @staticmethod
    def _point_for_cell(obstacle_map, row, col):
        return (
            float(obstacle_map.origin_x_m + (col + 0.5) * obstacle_map.cell_m),
            float(obstacle_map.origin_z_m + (row + 0.5) * obstacle_map.cell_m),
        )
