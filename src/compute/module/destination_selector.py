"""Select a stable destination or report that the way ahead is clear.

This module deliberately stops at destination selection.  It does not build a
path or decide how a destination should be encoded on the tactile grip.
"""

from dataclasses import dataclass
from collections import deque
import math
from time import monotonic

import cv2
import numpy as np

from .obstacle_map import ObstacleMap


@dataclass(frozen=True)
class DestinationProfile:
    """Acceptance settings for one kind of environment."""

    min_distance_m: float
    min_clearance_m: float
    preferred_clearance_m: float
    open_space_radius_m: float
    min_open_fraction: float


# Keep the original behavior available by name.  Apartment navigation is more
# useful with a nearby, narrower known floor patch; UNKNOWN cells on the way to
# that patch are acceptable, but known hazards are never treated as clear.
DESTINATION_PROFILES = {
    "open_space": DestinationProfile(
        min_distance_m=0.8,
        min_clearance_m=0.25,
        preferred_clearance_m=0.65,
        open_space_radius_m=0.45,
        min_open_fraction=0.0,
    ),
    "apartment": DestinationProfile(
        min_distance_m=0.45,
        min_clearance_m=0.05,
        preferred_clearance_m=0.30,
        open_space_radius_m=0.20,
        min_open_fraction=0.20,
    ),
}


@dataclass(frozen=True)
class Destination:
    """A destination point in the persistent world/map coordinate frame."""

    x_m: float
    z_m: float
    clearance_m: float = 0.0
    open_fraction: float = 0.0


@dataclass(frozen=True)
class DestinationSelection:
    """The selected destination and why selection stopped."""

    destination: Destination | None
    candidate_count: int
    tracking_ok: bool
    reason: str
    clear_ahead: bool = False


class AdaptiveDestinationSelector:
    """Choose between strict and apartment acceptance as map evidence changes.

    The selector is intentionally conservative about changing modes.  It
    samples both profiles every *profile_interval_s* and uses a short history
    of whether the strict profile can find a destination.  A single missing
    target therefore does not change the behavior being delivered to the user.
    """

    def __init__(self, profile_interval_s=1.5, history_size=4):
        if profile_interval_s <= 0:
            raise ValueError("profile_interval_s must be positive")
        if history_size < 2:
            raise ValueError("history_size must be at least 2")
        self.profile_interval_s = float(profile_interval_s)
        self.history_size = int(history_size)
        self.reset()

    @property
    def profile(self):
        return self._active_profile

    def reset(self):
        # Apartment behavior is the safer useful startup choice while the map
        # is still small. Open-space behavior is promoted once it proves it can
        # keep finding strict destinations.
        self._active_profile = "apartment"
        self._strict_history = deque(maxlen=self.history_size)
        self._last_profile_update_s = -float("inf")
        self._previous_destination = None

    def update(self, obstacle_map, pose=None, timestamp_s=None):
        now_s = monotonic() if timestamp_s is None else float(timestamp_s)
        if (not self._strict_history or
                now_s - self._last_profile_update_s >= self.profile_interval_s):
            strict = select_destination(
                obstacle_map,
                pose=pose,
                profile="open_space",
                previous_destination=self._previous_destination,
            )
            apartment = select_destination(
                obstacle_map,
                pose=pose,
                profile="apartment",
                previous_destination=self._previous_destination,
            )
            self._strict_history.append(
                strict.destination is not None or strict.clear_ahead
            )
            self._last_profile_update_s = now_s
            self._update_profile()
            # If an open-space run suddenly becomes confined, use the
            # apartment candidate immediately rather than waiting for the
            # history window to fill with misses. Promotion back to strict
            # mode remains hysteretic.
            if (self._active_profile == "open_space" and
                    strict.destination is None and apartment.destination is not None):
                self._active_profile = "apartment"
            selection = (
                strict if self._active_profile == "open_space" else apartment
            )
        else:
            selection = select_destination(
                obstacle_map,
                pose=pose,
                profile=self._active_profile,
                previous_destination=self._previous_destination,
            )
        self._previous_destination = selection.destination
        return selection, self._active_profile

    def _update_profile(self):
        if len(self._strict_history) < self.history_size:
            return
        strict_successes = sum(self._strict_history)
        if self._active_profile == "apartment" and strict_successes >= 3:
            self._active_profile = "open_space"
        elif self._active_profile == "open_space" and strict_successes <= 1:
            self._active_profile = "apartment"


def select_destination(
    obstacle_map,
    pose=None,
    *,
    profile="open_space",
    max_distance_m=None,
    min_distance_m=None,
    min_clearance_m=None,
    preferred_clearance_m=None,
    open_space_radius_m=None,
    min_open_fraction=None,
    previous_destination=None,
):
    """Choose a known-free point that is likely to be useful to walk toward.

    Candidates are free map cells in front of the current pose.  They are
    scored using four deliberately simple signals:

    * forward alignment, so a hallway remains a hallway;
    * distance, so the target is not continually replaced by the next nearby
      floor cell;
    * clearance and local free-space area, so a tight corner is less attractive
      than an open room;
    * a small bonus for the previous destination, which gives the choice hysteresis
      against individual map updates.

    Path feasibility is deliberately not checked here.  The navigator passes
    the selected destination to a path finder, which may be replaced without
    changing destination selection.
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
    min_open_fraction = (
        profile_defaults.min_open_fraction
        if min_open_fraction is None else float(min_open_fraction)
    )
    pose = pose if pose is not None else getattr(obstacle_map, "pose", None)
    tracking_ok = bool(
        pose is not None
        and getattr(pose, "tracking_ok", False)
        and getattr(obstacle_map, "tracking_ok", False)
    )
    if not tracking_ok:
        return DestinationSelection(None, 0, False, "tracking unavailable")

    states = np.asarray(obstacle_map.state_grid())
    if states.ndim != 2 or not states.size:
        return DestinationSelection(None, 0, True, "map is empty")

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
    if not 0 <= min_open_fraction < 1:
        raise ValueError("minimum open fraction must be between zero and one")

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
    open_kernel = max(1, int(round(open_space_radius_m / cell_m))) * 2 + 1
    open_fraction = cv2.boxFilter(
        free.astype(np.float32), -1, (open_kernel, open_kernel), normalize=True
    )
    candidate &= free_distance >= float(min_clearance_m)
    candidate &= open_fraction >= min_open_fraction

    # A green patch to one side should not create a turn when the forward
    # view has no known blocking hazard. The right answer in that situation is
    # to keep walking straight and let the next frame reveal more space.
    if not _has_forward_blocking_cell(
        states, obstacle_map, pose, max_distance_m=max_distance_m
    ):
        return DestinationSelection(
            None,
            int(np.count_nonzero(candidate)),
            True,
            "clear ahead",
            True,
        )

    candidate_indices = np.flatnonzero(candidate)
    if not len(candidate_indices):
        return DestinationSelection(None, 0, True, "no known free destination")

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

    previous_xz = _previous_xz(previous_destination)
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
    destination = Destination(
        x_m=float(x[best_row, best_col]),
        z_m=float(z[best_row, best_col]),
        clearance_m=float(clearance[best]),
        open_fraction=float(local_open_score[best]),
    )
    return DestinationSelection(
        destination, int(len(candidate_indices)), True, "selected known free space"
    )


def _previous_xz(previous_destination):
    if previous_destination is None:
        return None
    if isinstance(previous_destination, Destination):
        return previous_destination.x_m, previous_destination.z_m
    try:
        x_m, z_m = previous_destination
    except (TypeError, ValueError):
        return None
    return float(x_m), float(z_m)


def _has_forward_blocking_cell(states, obstacle_map, pose, *, max_distance_m,
                               width_deg=46.0):
    """Return whether a known hazard occupies the forward viewing cone."""
    rows, cols = np.nonzero(np.isin(
        states,
        (ObstacleMap.OBSTACLE, ObstacleMap.DANGER, ObstacleMap.REMEMBERED),
    ))
    if not len(rows):
        return False
    cell_m = float(obstacle_map.cell_m)
    x = float(obstacle_map.origin_x_m) + (cols + 0.5) * cell_m
    z = float(obstacle_map.origin_z_m) + (rows + 0.5) * cell_m
    dx = x - float(pose.x_m)
    dz = z - float(pose.z_m)
    cosine = math.cos(float(pose.yaw_rad))
    sine = math.sin(float(pose.yaw_rad))
    forward = sine * dx + cosine * dz
    lateral = cosine * dx - sine * dz
    bearing_deg = np.degrees(np.arctan2(lateral, forward))
    min_range_m = float(obstacle_map.settings.get("min_range_m", 0.5))
    return bool(np.any(
        (forward >= min_range_m)
        & (forward <= max_distance_m)
        & (np.abs(bearing_deg) <= width_deg / 2.0)
    ))
