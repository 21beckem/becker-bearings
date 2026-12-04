"""Interactive 3D point-cloud view used by the developer screen."""

import numpy as np

from compute.module.image_tools import ImageTools
from compute.module.point_cloud import PointCloud
from compute.module.map_geometry import camera_to_gravity

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)


class PointCloudPanel(QWidget):
    """Render the latest depth result while keeping the user's camera view."""

    _MAX_POINTS = 100_000
    _MIN_POINT_SIZE = 1.0
    _MAX_POINT_SIZE = 12.0
    _POINT_SIZE_STEP = 1.0

    def __init__(self, point_size=2.0, parent=None):
        super().__init__(parent)
        self.setObjectName("panel")
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumSize(0, 0)
        self._pg = None
        self._view = None
        self._scatter = None
        self._last_points = None
        self._first_frame = True
        self._fit_pending = False
        self._rotation_grav_cam = None
        self._camera_height_m = None
        self._point_size = self._clamp_point_size(point_size)
        self._hint_suffix = "floor alignment pending"
        self._base_hint = "Left-drag: orbit  |  Ctrl+Left-drag: pan  |  Wheel: zoom"

        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(4)

        controls = QHBoxLayout()
        self._hint = QLabel(self._hint_text("floor alignment pending"))
        self._hint.setObjectName("pointCloudHint")
        self._hint.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self._hint.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        controls.addWidget(self._hint, 1)
        self._count = QLabel("0 points")
        self._count.setObjectName("pointCloudCount")
        self._count.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        controls.addWidget(self._count)
        self._reset = QPushButton("Reset view")
        self._reset.setObjectName("pointCloudReset")
        self._reset.clicked.connect(self.reset_view)
        controls.addWidget(self._reset)
        layout.addLayout(controls)

        try:
            import pyqtgraph as pg
            import pyqtgraph.opengl as gl
        except ImportError as error:
            self._hint.setText("Point-cloud view unavailable: install pyqtgraph, then run src/requirements.py")
            self._count.setText(str(error))
            self._reset.setEnabled(False)
            return

        self._pg = pg
        self._view = gl.GLViewWidget(self)
        self._view.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self._view.setMinimumSize(0, 0)
        self._view.setBackgroundColor("#101416")
        self._view.setCameraPosition(distance=1.0, elevation=-89.0, azimuth=90)
        layout.addWidget(self._view, 1)

        grid = gl.GLGridItem()
        grid.rotate(90, 1, 0, 0)
        self._view.addItem(grid)

        axis = gl.GLAxisItem()
        axis.setSize(0.5, 0.5, 0.5)
        self._view.addItem(axis)

        self._scatter = gl.GLScatterPlotItem(
            pos=np.zeros((0, 3), dtype=np.float32),
            color=np.zeros((0, 4), dtype=np.float32),
            size=self._point_size,
            pxMode=True,
            # The pyqtgraph default is additive blending, which makes dense
            # clouds brighten as point sprites overlap or grow. Point colors
            # are already opaque, so depth-tested opaque rendering preserves
            # their palette at every point size and zoom level.
            glOptions="opaque",
        )
        self._view.addItem(self._scatter)

    def set_result(self, result, floor=None):
        """Replace the points for one frame without changing the camera view."""
        if self._scatter is None:
            return

        had_alignment = self._rotation_grav_cam is not None
        if (floor is not None and getattr(floor, "usable", False) and
                floor.rotation_grav_cam is not None and floor.height_m is not None):
            rotation = np.asarray(floor.rotation_grav_cam, dtype=np.float64)
            height = float(floor.height_m)
            if rotation.shape == (3, 3) and np.isfinite(rotation).all() and np.isfinite(height):
                self._rotation_grav_cam = rotation
                self._camera_height_m = height
                self._hint_suffix = "gravity-aligned floor"
                self._hint.setText(self._hint_text(self._hint_suffix))
                if not had_alignment:
                    self._fit_pending = True

        cloud = PointCloud.from_depth(result, min_confidence=1)
        points = cloud.points
        if len(points) > self._MAX_POINTS:
            indices = np.linspace(0, len(points) - 1, self._MAX_POINTS, dtype=np.int64)
            points = points[indices]
            intensity = cloud.intensity[indices]
            disparity = cloud.disparity[indices] if cloud.disparity is not None else None
            confidence = cloud.confidence[indices] if cloud.confidence is not None else None
        else:
            intensity = cloud.intensity
            disparity = cloud.disparity
            confidence = cloud.confidence

        if len(points) == 0:
            self._scatter.setData(
                pos=np.zeros((0, 3), dtype=np.float32),
                color=np.zeros((0, 4), dtype=np.float32),
            )
            self._last_points = None
            self._count.setText("0 points")
            return

        if self._rotation_grav_cam is not None:
            display_points = camera_to_gravity(
                points, self._rotation_grav_cam, self._camera_height_m
            ).astype(np.float32)
        else:
            display_points = np.array(points, dtype=np.float32, copy=True)
            # Until a usable floor is available, show a conventional Y-up
            # camera frame while retaining the live data.
            display_points[:, 1] *= -1
        # The fixed top-down GL camera presents its X axis right-to-left.
        # Reverse it at the display boundary so the cloud has the same
        # left/right orientation as the source disparity image.
        display_points[:, 0] *= -1
        colors = self._colors(result, disparity, confidence, intensity)
        self._scatter.setData(pos=display_points, color=colors)
        self._last_points = display_points
        self._count.setText(f"{len(display_points):,} points")
        if self._first_frame or self._fit_pending:
            self._first_frame = False
            self._fit_pending = False
            self._fit(display_points)

    def set_trace_layer(self, layer, result=None):
        """Display an explicitly-declared trace point layer."""
        if self._scatter is None:
            return
        values = np.asarray(layer.values)
        if values.ndim != 2 or values.shape[1] < 3:
            self._clear_points("Layer is not an Nx3 point cloud")
            return
        points = np.asarray(values[:, :3], dtype=np.float32)
        rejection_reason = layer.rejection_reason
        accepted = layer.accepted
        color_values = getattr(layer, "color_values", None)
        color_max = getattr(layer, "color_max", None)
        if color_values is None and result is not None:
            source_indices = getattr(layer, "source_indices", None)
            disparity = getattr(result, "disparity", None)
            if source_indices is not None and disparity is not None:
                source_indices = np.asarray(source_indices)
                if (source_indices.ndim == 2 and source_indices.shape[1] >= 2 and
                        len(source_indices) == len(points)):
                    rows = source_indices[:, 0].astype(np.intp, copy=False)
                    cols = source_indices[:, 1].astype(np.intp, copy=False)
                    in_bounds = (
                        (rows >= 0) & (rows < disparity.shape[0]) &
                        (cols >= 0) & (cols < disparity.shape[1])
                    )
                    if np.all(in_bounds):
                        color_values = np.asarray(disparity[rows, cols])
                        color_max = getattr(result, "max_disparity", None)
        if accepted is not None and len(accepted) == len(points):
            keep = np.asarray(accepted, dtype=bool)
            points = points[keep]
            if color_values is not None and len(color_values) == len(keep):
                color_values = np.asarray(color_values)[keep]
            if rejection_reason is not None and len(rejection_reason) == len(keep):
                rejection_reason = np.asarray(rejection_reason)[keep]
        points = self._trace_display_points(points, layer.coordinate_frame)
        if len(points) > self._MAX_POINTS:
            indices = np.linspace(0, len(points) - 1, self._MAX_POINTS, dtype=np.int64)
            points = points[indices]
            if color_values is not None and len(color_values) >= len(indices):
                color_values = np.asarray(color_values)[indices]
            if rejection_reason is not None and len(rejection_reason) >= len(indices):
                rejection_reason = np.asarray(rejection_reason)[indices]
        if len(points) == 0:
            self._clear_points("0 points")
            return
        colors = self._trace_colors(
            points, rejection_reason, color_values, color_max,
            metadata=getattr(layer, "metadata", None))
        self._scatter.setData(pos=points, color=colors)
        self._last_points = points
        frame = getattr(layer, "coordinate_frame", None) or "unspecified frame"
        self._hint_suffix = frame
        self._hint.setText(self._hint_text(self._hint_suffix))
        self._count.setText(f"{len(points):,} points")
        if self._first_frame:
            self._first_frame = False
            self._fit(points)

    @classmethod
    def _clamp_point_size(cls, size):
        return max(cls._MIN_POINT_SIZE, min(cls._MAX_POINT_SIZE, float(size)))

    def _hint_text(self, suffix):
        return (f"{self._base_hint}  |  Points: [ decrease / ] increase "
                f"({self._point_size:g}px)  |  {suffix}")

    @property
    def point_size(self):
        return self._point_size

    def set_point_size(self, size):
        """Set the rendered point size in screen pixels."""
        self._point_size = self._clamp_point_size(size)
        if self._scatter is not None:
            self._scatter.setData(size=self._point_size)
        self._hint.setText(self._hint_text(self._hint_suffix))
        return self._point_size

    def adjust_point_size(self, delta):
        return self.set_point_size(self._point_size + float(delta))

    @staticmethod
    def _trace_display_points(points, coordinate_frame):
        """Convert declared trace coordinates to the viewer's X/right, Y/up, Z/forward axes."""
        points = np.array(points, dtype=np.float32, copy=True)
        if coordinate_frame == "camera":
            # OpenCV camera coordinates use Y down; the 3D viewer uses Y up.
            points[:, 1] *= -1.0
        elif coordinate_frame == "world_xz":
            # ObstacleMap records (world X, world Z, height), while the viewer
            # expects (X, height, forward Z).
            points = points[:, (0, 2, 1)]
        # The fixed top-down GL camera presents the viewer's X axis
        # right-to-left. Keep every X-right coordinate frame aligned with the
        # image panels and with the live cloud above.
        points[:, 0] *= -1.0
        return points

    def _clear_points(self, message):
        self._scatter.setData(
            pos=np.zeros((0, 3), dtype=np.float32),
            color=np.zeros((0, 4), dtype=np.float32),
        )
        self._last_points = None
        self._count.setText(message)

    @staticmethod
    def _trace_colors(points, rejection_reason=None, color_values=None,
                      color_max=None, metadata=None):
        if ((metadata or {}).get("color_map") == "classification" and
                color_values is not None and len(color_values) == len(points)):
            palette = np.array([
                (100, 100, 100),  # unknown/rejected
                (45, 190, 75),    # floor
                (235, 45, 45),    # obstacle
                (220, 55, 190),   # danger
                (235, 170, 35),   # far hint
                (84, 130, 161),   # outside map
            ], np.float32) / 255.0
            codes = np.asarray(color_values, dtype=np.intp)
            codes = np.clip(codes, 0, len(palette) - 1)
            rgb = palette[codes]
            return np.column_stack((rgb, np.ones(len(rgb), dtype=np.float32)))
        if color_values is not None and len(color_values) == len(points):
            values = np.asarray(color_values, dtype=np.float32)
            finite = np.isfinite(values)
            if finite.any():
                maximum = color_max
                if maximum is None:
                    maximum = float(np.max(values[finite]))
                safe_values = np.where(finite, values, 0.0)
                bgr = ImageTools.disparity_color_map(
                    safe_values.reshape(-1, 1), maximum
                )[:, 0]
                rgb = bgr[:, ::-1].astype(np.float32) / 255.0
            else:
                rgb = np.full((len(points), 3), 0.6, dtype=np.float32)
        else:
            values = np.asarray(points[:, 2], dtype=np.float32)
            finite = np.isfinite(values)
            if not finite.any():
                rgb = np.full((len(points), 3), 0.6, dtype=np.float32)
            else:
                bgr = ImageTools.distance_color_map(values.reshape(-1, 1))[:, 0]
                rgb = bgr[:, ::-1].astype(np.float32) / 255.0
        if rejection_reason is not None and len(rejection_reason) == len(points):
            rejected = np.asarray(rejection_reason) != 0
            rgb[rejected] *= 0.45
        return np.column_stack((rgb, np.ones(len(rgb), dtype=np.float32)))

    @staticmethod
    def _colors(result, disparity, confidence, intensity):
        """Use the disparity palette, with weak matches dimmed like the 2D view."""
        if disparity is None:
            gray = np.asarray(intensity, dtype=np.uint8)
            rgb = np.repeat(gray[:, None], 3, axis=1).astype(np.float32) / 255.0
        else:
            bgr = ImageTools.disparity_color_map(
                disparity.reshape(-1, 1), result.max_disparity
            )[:, 0]
            rgb = bgr[:, ::-1].astype(np.float32) / 255.0
            if confidence is not None:
                weak = confidence == 1
                rgb[weak] *= 0.35
        return np.column_stack((rgb, np.ones(len(rgb), dtype=np.float32)))

    def reset_view(self):
        """Return to a camera-perspective view of the current cloud."""
        if self._view is None:
            return
        if self._last_points is None:
            self._set_camera_perspective(1.0)
        else:
            self._fit(self._last_points)

    def _fit(self, points):
        # Put the virtual camera at its fitted gravity-frame height and aim at
        # the floor ahead of it. This preserves the camera position while
        # showing the scene and floor instead of looking horizontally over it.
        target_z = max(0.5, float(np.median(points[:, 2])))
        self._set_camera_perspective(target_z)

    def _set_camera_perspective(self, target_z):
        camera_y = 0.0 if self._camera_height_m is None else float(self._camera_height_m)
        if camera_y > 0.05:
            target_y = 0.0
            vertical = camera_y - target_y
            distance = float(np.hypot(vertical, target_z))
            elevation = float(np.degrees(np.arctan2(-target_z, vertical)))
        else:
            target_y = 0.0
            distance = max(0.5, float(target_z))
            elevation = -89.0
        self._view.setCameraPosition(
            pos=self._pg.Vector(0, target_y, target_z),
            distance=distance,
            elevation=elevation,
            azimuth=90,
        )
