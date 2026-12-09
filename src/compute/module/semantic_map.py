"""Persistent semantic objects derived from Gemini boxes and CREStereo depth."""

from dataclasses import dataclass
import math

import numpy as np

from .map_geometry import camera_to_gravity, gravity_to_world_xz


@dataclass(frozen=True)
class ObjectRule:
    """Geometry and memory policy for one supported semantic class."""

    shape: str
    default_length_m: float
    default_width_m: float
    min_length_m: float
    max_length_m: float
    min_width_m: float
    max_width_m: float
    typical_height_m: float
    match_distance_m: float
    removal_coverage: float
    smoothing: float
    color_bgr: tuple[int, int, int]


OBJECT_RULES = {
    "chair": ObjectRule("footprint", 0.55, 0.55, 0.30, 1.00, 0.30, 1.00,
                        0.90, 0.90, 0.60, 0.40, (30, 210, 255)),
    "door": ObjectRule("portal", 0.90, 0.15, 0.60, 1.50, 0.08, 0.35,
                       2.05, 1.10, 0.70, 0.30, (255, 170, 30)),
    "table": ObjectRule("footprint", 1.20, 0.80, 0.50, 3.00, 0.40, 2.00,
                        0.75, 1.40, 0.65, 0.35, (40, 225, 120)),
    "stairs-up": ObjectRule("run", 1.80, 1.20, 0.70, 5.00, 0.60, 3.00,
                            1.50, 2.00, 0.65, 0.35, (225, 110, 255)),
    "stairs-down": ObjectRule("run", 1.80, 1.20, 0.70, 5.00, 0.60, 3.00,
                              1.50, 2.00, 0.65, 0.35, (190, 70, 240)),
    "step-up": ObjectRule("edge", 0.45, 1.00, 0.15, 1.20, 0.40, 3.00,
                          0.18, 1.30, 0.60, 0.40, (60, 180, 255)),
    "step-down": ObjectRule("edge", 0.45, 1.00, 0.15, 1.20, 0.40, 3.00,
                            0.18, 1.30, 0.60, 0.40, (40, 120, 230)),
    "person": ObjectRule("dynamic", 0.55, 0.45, 0.30, 1.00, 0.25, 0.90,
                         1.70, 1.25, 0.40, 0.65, (80, 255, 255)),
    # "bag": ObjectRule("dynamic", 0.45, 0.30, 0.15, 1.20, 0.12, 0.90,
    #                   0.55, 0.90, 0.45, 0.55, (255, 90, 170)),
}


@dataclass(frozen=True)
class ProjectedObject:
    name: str
    x_m: float
    z_m: float
    length_m: float
    width_m: float
    yaw_rad: float
    box_2d: tuple[int, int, int, int]


@dataclass(frozen=True)
class SemanticObject:
    object_id: int
    name: str
    x_m: float
    z_m: float
    length_m: float
    width_m: float
    yaw_rad: float
    first_seen_s: float
    last_seen_s: float
    observations: int
    map_epoch: int

    def corners(self):
        """World X/Z corners of the oriented 2D bounding box."""
        forward = np.array([math.sin(self.yaw_rad), math.cos(self.yaw_rad)])
        right = np.array([math.cos(self.yaw_rad), -math.sin(self.yaw_rad)])
        center = np.array([self.x_m, self.z_m])
        half_forward = forward * self.length_m / 2.0
        half_right = right * self.width_m / 2.0
        return np.array([
            center - half_forward - half_right,
            center - half_forward + half_right,
            center + half_forward + half_right,
            center + half_forward - half_right,
        ])


@dataclass(frozen=True)
class ObservationView:
    frame_id: int
    timestamp_s: float
    x_m: float
    z_m: float
    yaw_rad: float
    hfov_rad: float
    min_range_m: float
    max_range_m: float


@dataclass(frozen=True)
class SemanticMapSnapshot:
    objects: tuple[SemanticObject, ...] = ()
    last_view: ObservationView | None = None
    map_epoch: int = 0
    removed_objects: int = 0
    recognition_status: object = None
    show_cone: bool = True
    label_text_scale: float = 0.60


def _box_pixels(box_2d, shape):
    height, width = shape[:2]
    ymin, xmin, ymax, xmax = box_2d
    return (
        int(np.clip(np.floor(ymin * height / 1000.0), 0, height)),
        int(np.clip(np.floor(xmin * width / 1000.0), 0, width)),
        int(np.clip(np.ceil(ymax * height / 1000.0), 0, height)),
        int(np.clip(np.ceil(xmax * width / 1000.0), 0, width)),
    )


def _object_camera_points(output, detection, min_pixels=8):
    result = output.result
    top, left, bottom, right = _box_pixels(
        detection.box_2d, result.disparity.shape
    )
    if bottom - top < 2 or right - left < 2:
        return None
    box_h, box_w = bottom - top, right - left
    roi_top = top + int(round(0.30 * box_h))
    roi_bottom = top + max(1, int(round(0.95 * box_h)))
    roi_left = left + int(round(0.12 * box_w))
    roi_right = left + max(1, int(round(0.88 * box_w)))
    disparity = result.disparity[roi_top:roi_bottom, roi_left:roi_right]
    confidence = result.confidence[roi_top:roi_bottom, roi_left:roi_right]
    rows, cols = np.nonzero((disparity > 0) & (confidence >= 1))
    if len(rows) < min_pixels:
        return None
    rows, cols = rows + roi_top, cols + roi_left
    disp = result.disparity[rows, cols].astype(np.float64)
    pixels = np.stack((cols, rows, disp, np.ones_like(disp)))
    homogeneous = np.asarray(result.Q, np.float64) @ pixels
    w = homogeneous[3]
    valid = np.isfinite(homogeneous).all(axis=0) & (w > 1e-9)
    if np.count_nonzero(valid) < min_pixels:
        return None
    points = (homogeneous[:3, valid] / w[valid]).T
    points = points[np.isfinite(points).all(axis=1) & (points[:, 2] > 0)]
    if len(points) < min_pixels:
        return None
    foreground = float(np.percentile(points[:, 2], 25))
    tolerance = max(0.15, foreground * 0.12)
    points = points[points[:, 2] <= foreground + tolerance]
    return points if len(points) >= min_pixels else None


def project_object(output, detection, min_pixels=8):
    """Project a Gemini box into an oriented world-space rectangle."""
    rule = OBJECT_RULES.get(detection.name)
    floor = output.floor
    if (rule is None or not getattr(output.pose, "tracking_ok", False) or
            not getattr(floor, "usable", False) or
            floor.rotation_grav_cam is None or floor.height_m is None):
        return None
    points = _object_camera_points(output, detection, min_pixels=min_pixels)
    if points is None:
        return None
    gravity = camera_to_gravity(
        points, floor.rotation_grav_cam, floor.height_m
    )
    x_world, z_world = gravity_to_world_xz(gravity, output.pose)
    world = np.column_stack((x_world, z_world))
    world = world[np.isfinite(world).all(axis=1)]
    if len(world) < min_pixels:
        return None
    center = np.median(world, axis=0)
    centered = world - center
    covariance = centered.T @ centered / max(1, len(centered) - 1)
    _, vectors = np.linalg.eigh(covariance)
    long_axis = vectors[:, -1]
    if long_axis[1] < 0:
        long_axis = -long_axis
    wide_axis = np.array([long_axis[1], -long_axis[0]])
    long_values = centered @ long_axis
    wide_values = centered @ wide_axis
    measured_length = float(np.percentile(long_values, 90) -
                            np.percentile(long_values, 10))
    measured_width = float(np.percentile(wide_values, 90) -
                           np.percentile(wide_values, 10))
    length = float(np.clip(
        max(measured_length, rule.default_length_m * 0.75),
        rule.min_length_m, rule.max_length_m,
    ))
    width = float(np.clip(
        max(measured_width, rule.default_width_m * 0.75),
        rule.min_width_m, rule.max_width_m,
    ))
    yaw = math.atan2(float(long_axis[0]), float(long_axis[1]))
    return ProjectedObject(
        detection.name, float(center[0]), float(center[1]), length, width,
        yaw, detection.box_2d,
    )


def _hfov(result):
    try:
        focal = float(result.Q[2, 3])
        width = int(result.disparity.shape[1])
    except (AttributeError, IndexError, TypeError, ValueError):
        return math.radians(46.0)
    if not math.isfinite(focal) or focal <= 0 or width <= 0:
        return math.radians(46.0)
    return 2.0 * math.atan(width / (2.0 * focal))


def _angle_delta(value, reference):
    return (value - reference + math.pi) % (2.0 * math.pi) - math.pi


def _aligned_rectangle_angle(new_angle, old_angle):
    """Rectangles are unchanged by a 180-degree rotation."""
    return (new_angle - old_angle + math.pi / 2) % math.pi - math.pi / 2


class SemanticObjectMap:
    """Session-persistent semantic rectangles, partitioned by map epoch."""

    def __init__(self, config):
        settings = config.get("recognition", {})
        map_settings = config.get("map", {})
        self.min_range_m = float(map_settings.get("min_range_m", 0.5))
        self.max_range_m = float(map_settings.get("max_range_m", 3.0))
        self.max_objects = max(1, int(settings.get("max_objects", 200)))
        self.cone_samples = max(3, int(settings.get("cone_samples", 9)))
        self.show_cone = bool(settings.get("show_cone", True))
        self.label_text_scale = max(
            0.1, min(2.0, float(settings.get("label_text_scale", 0.60)))
        )
        self._epochs = {0: {}}
        self._epoch = 0
        self._next_id = 1
        self._last_view = None
        self._removed = 0

    @property
    def _objects(self):
        return self._epochs.setdefault(self._epoch, {})

    @property
    def map_epoch(self):
        return self._epoch

    def set_epoch(self, epoch):
        self._epoch = int(epoch)
        self._epochs.setdefault(self._epoch, {})
        self._last_view = None

    def _view(self, output):
        pose = output.pose
        if not getattr(pose, "tracking_ok", False):
            return None
        return ObservationView(
            int(output.frame_id), float(output.timestamp_s),
            float(pose.x_m), float(pose.z_m), float(pose.yaw_rad),
            _hfov(output.result), self.min_range_m, self.max_range_m,
        )

    def _coverage(self, obj, view):
        values = np.linspace(-0.5, 0.5, self.cone_samples)
        forward_axis = np.array([math.sin(obj.yaw_rad), math.cos(obj.yaw_rad)])
        right_axis = np.array([math.cos(obj.yaw_rad), -math.sin(obj.yaw_rad)])
        center = np.array([obj.x_m, obj.z_m])
        points = np.array([
            center + forward_axis * (u * obj.length_m) +
            right_axis * (v * obj.width_m)
            for u in values for v in values
        ])
        delta = points - np.array([view.x_m, view.z_m])
        distance = np.hypot(delta[:, 0], delta[:, 1])
        bearing = np.arctan2(delta[:, 0], delta[:, 1])
        visible = (
            (distance >= view.min_range_m) &
            (distance <= view.max_range_m) &
            (np.abs(np.vectorize(_angle_delta)(bearing, view.yaw_rad)) <=
             view.hfov_rad / 2.0)
        )
        return float(np.count_nonzero(visible) / len(visible))

    @staticmethod
    def _protected_by_image_detection(obj, detections, view):
        dx, dz = obj.x_m - view.x_m, obj.z_m - view.z_m
        angle = _angle_delta(math.atan2(dx, dz), view.yaw_rad)
        normalized_x = 500.0 + 1000.0 * angle / view.hfov_rad
        for detection in detections:
            if detection.name != obj.name:
                continue
            _, xmin, _, xmax = detection.box_2d
            if xmin <= normalized_x <= xmax:
                return True
        return False

    def _match(self, projected, unavailable_ids):
        rule = OBJECT_RULES[projected.name]
        candidates = [
            obj for obj in self._objects.values()
            if obj.object_id not in unavailable_ids and obj.name == projected.name
        ]
        if not candidates:
            return None
        candidate = min(
            candidates,
            key=lambda obj: math.hypot(
                projected.x_m - obj.x_m, projected.z_m - obj.z_m
            ),
        )
        distance = math.hypot(
            projected.x_m - candidate.x_m,
            projected.z_m - candidate.z_m,
        )
        limit = rule.match_distance_m + 0.25 * max(
            candidate.length_m, projected.length_m
        )
        return candidate if distance <= limit else None

    def _updated(self, old, new, timestamp_s):
        alpha = OBJECT_RULES[new.name].smoothing
        yaw_delta = _aligned_rectangle_angle(new.yaw_rad, old.yaw_rad)
        return SemanticObject(
            old.object_id, old.name,
            old.x_m + alpha * (new.x_m - old.x_m),
            old.z_m + alpha * (new.z_m - old.z_m),
            old.length_m + alpha * (new.length_m - old.length_m),
            old.width_m + alpha * (new.width_m - old.width_m),
            old.yaw_rad + alpha * yaw_delta,
            old.first_seen_s, float(timestamp_s), old.observations + 1,
            self._epoch,
        )

    def _created(self, projected, timestamp_s):
        created = SemanticObject(
            self._next_id, projected.name, projected.x_m, projected.z_m,
            projected.length_m, projected.width_m, projected.yaw_rad,
            float(timestamp_s), float(timestamp_s), 1, self._epoch,
        )
        self._next_id += 1
        return created

    def observe(self, output, detections):
        """Integrate one successful Gemini response and its matched depth."""
        view = self._view(output)
        if view is None:
            return
        self._last_view = view
        matched_ids = set()
        for detection in detections:
            projected = project_object(output, detection)
            if projected is None:
                continue
            matched = self._match(projected, matched_ids)
            if matched is None:
                obj = self._created(projected, output.timestamp_s)
            else:
                obj = self._updated(matched, projected, output.timestamp_s)
            self._objects[obj.object_id] = obj
            matched_ids.add(obj.object_id)

        remove = []
        for obj in self._objects.values():
            if obj.object_id in matched_ids:
                continue
            if self._protected_by_image_detection(obj, detections, view):
                continue
            rule = OBJECT_RULES[obj.name]
            if self._coverage(obj, view) >= rule.removal_coverage:
                remove.append(obj.object_id)
        for object_id in remove:
            self._objects.pop(object_id, None)
            self._removed += 1

        while sum(len(objects) for objects in self._epochs.values()) > self.max_objects:
            epoch, object_id = min(
                ((epoch, obj.object_id)
                 for epoch, objects in self._epochs.items()
                 for obj in objects.values()),
                key=lambda item: self._epochs[item[0]][item[1]].last_seen_s,
            )
            self._epochs[epoch].pop(object_id, None)

    def snapshot(self, recognition_status=None):
        objects = tuple(sorted(self._objects.values(),
                               key=lambda item: item.object_id))
        return SemanticMapSnapshot(
            objects, self._last_view, self._epoch, self._removed,
            recognition_status, self.show_cone, self.label_text_scale,
        )
