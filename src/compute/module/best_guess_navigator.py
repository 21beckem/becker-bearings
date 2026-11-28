"""Select a stable, forward-biased destination from the obstacle map.

This module deliberately stops at destination selection.  It does not build a
path or decide how a destination should be encoded on the tactile grip.
"""

from dataclasses import dataclass
import math

import cv2
import numpy as np

from .obstacle_map import ObstacleMap


@dataclass(frozen=True)
class NavigatorProfile:
    """Acceptance settings for one kind of environment."""

    min_distance_m: float
    min_clearance_m: float
    preferred_clearance_m: float
    open_space_radius_m: float
    allow_unknown_path: bool


# Keep the original behavior available by name.  Apartment navigation is more
# useful with a nearby, narrower known floor patch; UNKNOWN cells on the way to
# that patch are acceptable, but known hazards are never treated as clear.
DESTINATION_PROFILES = {
    "open_space": NavigatorProfile(
        min_distance_m=0.8,
        min_clearance_m=0.25,
        preferred_clearance_m=0.65,
        open_space_radius_m=0.45,
        allow_unknown_path=False,
    ),
    "apartment": NavigatorProfile(
        min_distance_m=0.45,
        min_clearance_m=0.05,
        preferred_clearance_m=0.30,
        open_space_radius_m=0.20,
        allow_unknown_path=True,
    ),
}


@dataclass(frozen=True)
class NavigationTarget:
    """A point in the persistent world/map coordinate frame."""

    x_m: float
    z_m: float
    distance_m: float
    bearing_deg: float
    forward_m: float
    lateral_m: float
    score: float
    clearance_m: float
    open_fraction: float


@dataclass(frozen=True)
class NavigationSelection:
    """The best currently known destination and why selection stopped."""

    target: NavigationTarget | None
    candidate_count: int
    tracking_ok: bool
    reason: str


def select_best_guess_destination(
    obstacle_map,
    pose=None,
    *,
    profile="open_space",
    max_distance_m=None,
    min_distance_m=None,
    min_clearance_m=None,
    preferred_clearance_m=None,
    open_space_radius_m=None,
    allow_unknown_path=None,
    previous_target=None,
):
    """Choose a known-free point that is likely to be useful to walk toward.

    Candidates are free map cells in front of the current pose.  They are
    scored using four deliberately simple signals:

    * forward alignment, so a hallway remains a hallway;
    * distance, so the target is not continually replaced by the next nearby
      floor cell;
    * clearance and local free-space area, so a tight corner is less attractive
      than an open room;
    * a small bonus for the previous target, which gives the choice hysteresis
      against individual map updates.

    By default, a direct line to the chosen cell must contain known free floor
    after the camera's blind zone.  A more permissive profile may allow plain
    UNKNOWN cells along that line while still rejecting known obstacles,
    remembered obstacles, and danger cells.  This is only a conservative
    destination check; a real path planner can be added later without changing
    this API.
    """
    try:
        profile_defaults = DESTINATION_PROFILES[profile]
    except KeyError as error:
        raise ValueError(f"unknown destination profile: {profile!r}") from error
    min_distance_m = (
        profile_defaults.min_distance_m
        if min_distance_m is None else float(min_distance_m)
    )
    min_clearance_m = (
        profile_defaults.min_clearance_m
        if min_clearance_m is None else float(min_clearance_m)
    )
    preferred_clearance_m = (
        profile_defaults.preferred_clearance_m
        if preferred_clearance_m is None else float(preferred_clearance_m)
    )
    open_space_radius_m = (
        profile_defaults.open_space_radius_m
        if open_space_radius_m is None else float(open_space_radius_m)
    )
    allow_unknown_path = (
        profile_defaults.allow_unknown_path
        if allow_unknown_path is None else bool(allow_unknown_path)
    )

    pose = pose if pose is not None else getattr(obstacle_map, "pose", None)
    tracking_ok = bool(
        pose is not None
        and getattr(pose, "tracking_ok", False)
        and getattr(obstacle_map, "tracking_ok", False)
    )
    if not tracking_ok:
        return NavigationSelection(None, 0, False, "tracking unavailable")

    states = np.asarray(obstacle_map.state_grid())
    if states.ndim != 2 or not states.size:
        return NavigationSelection(None, 0, True, "map is empty")

    cell_m = float(obstacle_map.cell_m)
    if cell_m <= 0:
        raise ValueError("obstacle_map.cell_m must be positive")
    max_supported_m = float(obstacle_map.settings["max_range_m"])
    max_distance_m = (
        max_supported_m if max_distance_m is None else float(max_distance_m)
    )
    if min_distance_m <= 0 or max_distance_m <= min_distance_m:
        raise ValueError("destination range must be positive and increasing")
    if min_clearance_m <= 0 or preferred_clearance_m < min_clearance_m:
        raise ValueError("clearance values must be positive and increasing")

    rows, cols = np.indices(states.shape)
    x = float(obstacle_map.origin_x_m) + (cols + 0.5) * cell_m
    z = float(obstacle_map.origin_z_m) + (rows + 0.5) * cell_m
    dx = x - float(pose.x_m)
    dz = z - float(pose.z_m)
    cosine = math.cos(float(pose.yaw_rad))
    sine = math.sin(float(pose.yaw_rad))
    forward = sine * dx + cosine * dz
    lateral = cosine * dx - sine * dz
    distance = np.hypot(dx, dz)

    free = states == ObstacleMap.FREE
    # Treat remembered obstacles as blocking even when the map is configured
    # to display them as tentative.  A destination should not rely on a cell
    # that was only seen in the past.
    candidate = (
        free
        & (forward >= float(min_distance_m))
        & (forward <= max_distance_m)
        & (distance <= max_distance_m)
    )

    # Distance to the edge of known free floor.  Unknown cells count as an
    # edge, which keeps a goal inside a measured patch instead of placing it
    # on the frontier of the map.
    free_distance = cv2.distanceTransform(
        free.astype(np.uint8), cv2.DIST_L2, 3
    ) * cell_m
    candidate &= free_distance >= float(min_clearance_m)

    open_kernel = max(1, int(round(open_space_radius_m / cell_m))) * 2 + 1
    open_fraction = cv2.boxFilter(
        free.astype(np.float32), -1, (open_kernel, open_kernel), normalize=True
    )

    candidate_indices = np.flatnonzero(candidate)
    if not len(candidate_indices):
        return NavigationSelection(None, 0, True, "no known free destination")

    # Direct line checks are intentionally done only for candidate cells.  A
    # six-metre map at the configured resolution is small enough that this is
    # clearer and safer than trying to infer connectivity from morphology.
    path_ok = np.zeros(len(candidate_indices), dtype=bool)
    for index, flat in enumerate(candidate_indices):
        row, col = np.unravel_index(flat, states.shape)
        path_ok[index] = _direct_path_is_free(
            states,
            obstacle_map,
            pose,
            float(x[row, col]),
            float(z[row, col]),
            allow_unknown_path=allow_unknown_path,
        )
    candidate_indices = candidate_indices[path_ok]
    if not len(candidate_indices):
        return NavigationSelection(None, 0, True, "known floor is not directly reachable")

    row, col = np.unravel_index(candidate_indices, states.shape)
    candidate_forward = forward[row, col]
    candidate_lateral = lateral[row, col]
    candidate_distance = distance[row, col]
    candidate_bearing = np.degrees(
        np.arctan2(candidate_lateral, candidate_forward)
    )
    heading_score = np.cos(np.radians(np.abs(candidate_bearing)))
    distance_score = np.clip(
        (candidate_forward - min_distance_m)
        / max(max_distance_m - min_distance_m, cell_m),
        0.0,
        1.0,
    )
    clearance = free_distance[row, col]
    clearance_score = np.clip(
        (clearance - min_clearance_m)
        / max(preferred_clearance_m - min_clearance_m, cell_m),
        0.0,
        1.0,
    )
    local_open_score = open_fraction[row, col]

    # Forward direction is the strongest prior.  Distance, room to maneuver,
    # and local open floor decide among plausible directions.
    scores = (
        4.0 * heading_score
        + 1.35 * distance_score
        + 1.5 * clearance_score
        + 1.5 * local_open_score
    )

    previous_xz = _previous_xz(previous_target)
    if previous_xz is not None:
        previous_distance = np.hypot(
            x[row, col] - previous_xz[0], z[row, col] - previous_xz[1]
        )
        scores += 2.25 * np.exp(-previous_distance / max(cell_m * 8.0, 0.4))

    # Prefer farther cells only after the useful-space score has done its work.
    # This gives a hallway a long forward target without forcing the selector
    # to choose a map edge in a room.
    best = int(np.argmax(scores + candidate_forward * 1e-5))
    best_row, best_col = int(row[best]), int(col[best])
    target = NavigationTarget(
        x_m=float(x[best_row, best_col]),
        z_m=float(z[best_row, best_col]),
        distance_m=float(candidate_distance[best]),
        bearing_deg=float(candidate_bearing[best]),
        forward_m=float(candidate_forward[best]),
        lateral_m=float(candidate_lateral[best]),
        score=float(scores[best]),
        clearance_m=float(clearance[best]),
        open_fraction=float(local_open_score[best]),
    )
    return NavigationSelection(
        target, int(len(candidate_indices)), True, "selected known free space"
    )


def _previous_xz(previous_target):
    if previous_target is None:
        return None
    if isinstance(previous_target, NavigationTarget):
        return previous_target.x_m, previous_target.z_m
    try:
        x_m, z_m = previous_target
    except (TypeError, ValueError):
        return None
    return float(x_m), float(z_m)


def _direct_path_is_free(
    states, obstacle_map, pose, target_x, target_z, *, allow_unknown_path=False
):
    """Return whether the visible part of the direct approach is known floor."""
    cell_m = float(obstacle_map.cell_m)
    dx = target_x - float(pose.x_m)
    dz = target_z - float(pose.z_m)
    distance = math.hypot(dx, dz)
    steps = max(1, int(math.ceil(distance / (cell_m * 0.75))))
    near_m = float(obstacle_map.settings.get("min_range_m", 0.5))
    for fraction in np.linspace(0.0, 1.0, steps + 1)[1:]:
        if fraction * distance <= near_m:
            continue
        x_m = float(pose.x_m) + fraction * dx
        z_m = float(pose.z_m) + fraction * dz
        col = int(math.floor((x_m - obstacle_map.origin_x_m) / cell_m))
        row = int(math.floor((z_m - obstacle_map.origin_z_m) / cell_m))
        if not (0 <= row < states.shape[0] and 0 <= col < states.shape[1]):
            return False
        state = states[row, col]
        if state == ObstacleMap.FREE:
            continue
        if allow_unknown_path and state == ObstacleMap.UNKNOWN:
            continue
        return False
    return True
