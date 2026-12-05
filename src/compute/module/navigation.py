"""Destination-agnostic navigation state.

The navigator accepts either an automatic :class:`DestinationSelection` or a
manually supplied :class:`Destination`.  Steering, path planning, and tactile
encoding can be added here later without changing the destination selector.
"""

from dataclasses import dataclass
import math

from .destination_selector import Destination, DestinationSelection
from .path_finder import LocalPathFinder, PathPlan


@dataclass(frozen=True)
class NavigationState:
    """Current guidance state relative to the tracked pose."""

    destination: Destination | None
    distance_m: float | None
    bearing_deg: float | None
    forward_m: float | None
    lateral_m: float | None
    clear_ahead: bool
    tracking_ok: bool
    reason: str
    candidate_count: int = 0
    profile: str = ""
    path: PathPlan | None = None
    destination_mode: str = "best_guess"


class Navigator:
    """Hold a destination and expose pose-relative navigation state.

    Automatic selection is optional.  A future lens can call
    ``update(pose, destination=Destination(...))`` and receive the same state
    shape as the best-guess lens receives today.
    """

    def __init__(self, path_finder=None):
        self._destination = None
        self.path_finder = path_finder or LocalPathFinder()

    @property
    def destination(self):
        return self._destination

    def reset(self):
        self._destination = None

    def set_destination(self, destination):
        if not isinstance(destination, Destination):
            raise TypeError("destination must be a Destination")
        self._destination = destination

    def clear_destination(self):
        self._destination = None

    def update(self, pose, obstacle_map=None, *, selection=None, destination=None,
               clear_ahead=False, reason="", candidate_count=0,
               tracking_ok=None, profile="", destination_mode="best_guess"):
        """Return navigation state for an automatic or manual destination.

        Passing ``selection`` consumes the selector's current result and
        replaces the active destination, including clearing it when the
        selector reports ``clear_ahead`` or has no destination.  Passing a
        manual ``destination`` uses the same guidance calculations.  Passing
        neither keeps the current manual destination active.
        """
        if selection is not None and destination is not None:
            raise ValueError("pass either selection or destination, not both")
        if selection is not None:
            if not isinstance(selection, DestinationSelection):
                raise TypeError("selection must be a DestinationSelection")
            destination = selection.destination
            clear_ahead = selection.clear_ahead
            reason = selection.reason
            candidate_count = selection.candidate_count
            tracking_ok = selection.tracking_ok

        if clear_ahead:
            self.clear_destination()
        elif destination is not None:
            self.set_destination(destination)
        elif selection is not None:
            self.clear_destination()

        pose_tracking_ok = bool(
            pose is not None and getattr(pose, "tracking_ok", False)
        )
        if tracking_ok is None:
            tracking_ok = pose_tracking_ok
        else:
            tracking_ok = bool(tracking_ok and pose_tracking_ok)

        destination = self._destination
        if destination is None:
            return NavigationState(
                destination=None,
                distance_m=None,
                bearing_deg=None,
                forward_m=None,
                lateral_m=None,
                clear_ahead=bool(clear_ahead),
                tracking_ok=tracking_ok,
                reason=reason,
                candidate_count=int(candidate_count),
                profile=profile,
                destination_mode=destination_mode,
            )
        if not tracking_ok:
            return NavigationState(
                destination=destination,
                distance_m=None,
                bearing_deg=None,
                forward_m=None,
                lateral_m=None,
                clear_ahead=False,
                tracking_ok=False,
                reason="tracking unavailable",
                candidate_count=int(candidate_count),
                profile=profile,
                destination_mode=destination_mode,
            )

        path = self.path_finder.find_path(
            obstacle_map, pose, destination, profile=profile
        )

        dx = destination.x_m - float(pose.x_m)
        dz = destination.z_m - float(pose.z_m)
        cosine = math.cos(float(pose.yaw_rad))
        sine = math.sin(float(pose.yaw_rad))
        forward = sine * dx + cosine * dz
        lateral = cosine * dx - sine * dz
        distance = math.hypot(dx, dz)
        bearing = math.degrees(math.atan2(lateral, forward))
        return NavigationState(
            destination=destination,
            distance_m=float(distance),
            bearing_deg=float(bearing),
            forward_m=float(forward),
            lateral_m=float(lateral),
            clear_ahead=False,
            tracking_ok=True,
            reason=(reason or path.reason) if path.valid else path.reason,
            candidate_count=int(candidate_count),
            profile=profile,
            path=path,
            destination_mode=destination_mode,
        )
