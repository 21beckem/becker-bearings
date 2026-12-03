"""Interactive 3D point-cloud view used by the developer screen."""

import cv2
import numpy as np

from compute.module.point_cloud import PointCloud
from compute.module.map_geometry import camera_to_gravity

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)


class PointCloudPanel(QWidget):
    """Render the latest depth result while keeping the user's camera view."""

    _MAX_POINTS = 100_000

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("panel")
        self._pg = None
        self._view = None
        self._scatter = None
        self._last_points = None
        self._first_frame = True
        self._fit_pending = False
        self._rotation_grav_cam = None
        self._camera_height_m = None
        self._base_hint = "Left-drag: orbit  |  Ctrl+Left-drag: pan  |  Wheel: zoom"

        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(4)

        controls = QHBoxLayout()
        self._hint = QLabel(self._base_hint + "  |  floor alignment pending")
        self._hint.setObjectName("pointCloudHint")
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
            size=2.0,
            pxMode=True,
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
                self._hint.setText(self._base_hint + "  |  gravity-aligned floor")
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
        colors = self._colors(result, disparity, confidence, intensity)
        self._scatter.setData(pos=display_points, color=colors)
        self._last_points = display_points
        self._count.setText(f"{len(display_points):,} points")
        if self._first_frame or self._fit_pending:
            self._first_frame = False
            self._fit_pending = False
            self._fit(display_points)

    @staticmethod
    def _colors(result, disparity, confidence, intensity):
        """Use the disparity palette, with weak matches dimmed like the 2D view."""
        if disparity is None:
            gray = np.asarray(intensity, dtype=np.uint8)
            rgb = np.repeat(gray[:, None], 3, axis=1).astype(np.float32) / 255.0
        else:
            values = np.clip(
                disparity * (255.0 / result.max_disparity), 0, 255
            ).astype(np.uint8)
            bgr = cv2.applyColorMap(values.reshape(-1, 1), cv2.COLORMAP_TURBO)[:, 0]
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
