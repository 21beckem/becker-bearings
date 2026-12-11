"""PySide6 developer shell for the compute and lens layers."""

from pathlib import Path
import re
from time import monotonic

import cv2
import numpy as np

from compute.module.image_tools import ImageTools
from compute.module.trace import TraceDisplayMode
from compute.module.map_view import (
    MAP_STATE_PALETTE, render_best_guess_navigator, render_finger_rays,
    render_map,
)

try:
    from PySide6.QtCore import (
        QBuffer, QEvent, QIODevice, QPoint, QPointF, QRectF, Qt, QTimer,
    )
    from PySide6.QtGui import (
        QColor, QCursor, QImage, QKeyEvent, QKeySequence, QMouseEvent, QPainter, QPen,
        QPixmap, QShortcut, QTransform, QWheelEvent,
    )
    from PySide6.QtSvg import QSvgRenderer
    from PySide6.QtWidgets import (
        QApplication, QAbstractItemView, QGridLayout, QHBoxLayout, QHeaderView,
        QLabel, QLineEdit, QMainWindow, QTreeWidget, QTreeWidgetItem,
        QPushButton, QSlider, QVBoxLayout, QStackedWidget, QWidget, QComboBox,
    )
except ImportError as error:
    raise RuntimeError(
        "The screen UI requires PySide6. Run src/requirements.py first."
    ) from error

from .contracts import HandInputState, SettingSpec, TactileFrame, TactileState
from .grip_svg import (
    grip_transform_coefficients, oriented_grip_dimensions, read_grip_points,
    transform_grip_point,
)
from .debug import debug
from .point_cloud_view import PointCloudPanel
from .playback import PlaybackTimeline
from .remote_window import RemoteWindowServer, print_qr_code


def _image_to_pixmap(image):
    if image is None:
        return QPixmap()
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    else:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = np.ascontiguousarray(image)
    height, width, channels = image.shape
    qimage = QImage(image.data, width, height, channels * width, QImage.Format_RGB888)
    return QPixmap.fromImage(qimage.copy())


class ImagePanel(QLabel):
    def __init__(self, title, click_handler=None):
        super().__init__()
        self.setObjectName("panel")
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(160, 120)
        self.setText(title)
        self._pixmap = QPixmap()
        self._click_handler = click_handler

    def set_image(self, image):
        if image is None:
            self._pixmap = QPixmap()
            self.clear()
            return
        self._pixmap = _image_to_pixmap(image)
        self._refresh()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._refresh()

    def mousePressEvent(self, event):
        if self._click_handler is not None and not self._pixmap.isNull():
            position = event.position()
            scale = min(
                self.width() / self._pixmap.width(),
                self.height() / self._pixmap.height(),
            )
            display_width = self._pixmap.width() * scale
            display_height = self._pixmap.height() * scale
            left = (self.width() - display_width) / 2.0
            top = (self.height() - display_height) / 2.0
            if (left <= position.x() <= left + display_width and
                    top <= position.y() <= top + display_height):
                self._click_handler(
                    (position.x() - left) / display_width,
                    (position.y() - top) / display_height,
                )
        super().mousePressEvent(event)

    def _refresh(self):
        if self._pixmap.isNull():
            return
        self.setPixmap(self._pixmap.scaled(
            self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))


def _friendly_layer_name(layer):
    if layer.display_label:
        return layer.display_label
    return layer.name.rsplit(".", 1)[-1].replace("_", " ").replace("-", " ").title()


def _recording_display_name(path):
    """Format a recording filename for display without changing its path."""
    name = Path(path).stem
    if name.lower().endswith(("-flp", "_flp")):
        name = name[:-4]
    return re.sub(r"[-_]+", " ", name).strip()


def _trace_image(layer):
    values = np.asarray(layer.values)
    if layer.metadata.get("color_map") == "map_states" and values.ndim == 2:
        return np.flipud(MAP_STATE_PALETTE[values])
    if layer.metadata.get("color_map") == "disparity" and values.ndim == 2:
        max_disparity = layer.metadata.get("max_disparity")
        if max_disparity is None:
            max_disparity = max(float(np.nanmax(values)), 1.0)
        image = ImageTools.disparity_color_map(values, max_disparity)
        image[values <= 0] = (20, 20, 20)
        return image
    if values.ndim == 3 and values.shape[2] in (3, 4):
        image = values[:, :, :3]
        if image.dtype != np.uint8:
            finite = np.isfinite(image)
            high = float(np.nanmax(image[finite])) if finite.any() else 1.0
            low = float(np.nanmin(image[finite])) if finite.any() else 0.0
            image = np.clip((image - low) * 255.0 / max(high - low, 1e-6), 0, 255)
        return np.asarray(image, dtype=np.uint8)
    if values.ndim != 2:
        return None
    if values.dtype == bool:
        return values.astype(np.uint8) * 255
    values = values.astype(np.float64, copy=False)
    finite = np.isfinite(values)
    if not finite.any():
        return np.zeros(values.shape, dtype=np.uint8)
    low = float(values[finite].min())
    high = float(values[finite].max())
    return np.clip((values - low) * 255.0 / max(high - low, 1e-6), 0, 255).astype(np.uint8)


class DebugPanel(QWidget):
    """Live, metadata-driven browser for the latest compute trace."""

    def __init__(self, initial_view="disparity", settings=None, parent=None):
        super().__init__(parent)
        self.setObjectName("debugPanel")
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self._snapshot = None
        self._layers = {}
        self._catalog = {}
        self._tree_signature = None
        self._selected_name = None
        self._settings = settings
        stored = settings.values("debug_panel") if settings else {}
        stored_favorites = stored.get("favorites", ())
        self._favorites = set(stored_favorites if isinstance(stored_favorites, list) else ())
        stored_collapsed = stored.get("collapsed_groups", ())
        self._collapsed_groups = set(
            stored_collapsed if isinstance(stored_collapsed, list) else ()
        )
        self._restore_layer_name = stored.get("last_layer") or None
        self._restore_pending = self._restore_layer_name is not None
        stored_point_size = stored.get("point_size", PointCloudPanel._MIN_POINT_SIZE + 1.0)
        try:
            stored_point_size = float(stored_point_size)
        except (TypeError, ValueError):
            stored_point_size = 2.0
        self._initial_display_mode = (TraceDisplayMode.POINT_CLOUD
                                      if initial_view == "point-cloud"
                                      else TraceDisplayMode.IMAGE)

        self._tree = QTreeWidget()
        self._tree.setObjectName("debugLayers")
        self._tree.setHeaderHidden(True)
        self._tree.setColumnCount(2)
        self._tree.setIndentation(12)
        header_view = self._tree.header()
        header_view.setStretchLastSection(False)
        header_view.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        header_view.setSectionResizeMode(1, QHeaderView.ResizeMode.Fixed)
        self._tree.setColumnWidth(1, 22)
        self._tree.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        # Handle the action on press so a live snapshot refresh cannot replace
        # the row before the usual release-time itemClicked signal arrives.
        # The panel itself still receives startup focus, so this does not put
        # the search field or tree in the way of the global hotkeys initially.
        self._tree.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self._tree.itemPressed.connect(self._tree_clicked)
        self._tree.itemCollapsed.connect(self._group_collapsed)
        self._tree.itemExpanded.connect(self._group_expanded)

        self._search = QLineEdit()
        self._search.setObjectName("debugSearch")
        self._search.setPlaceholderText("Filter layers...")
        self._search.setClearButtonEnabled(True)
        self._search.textChanged.connect(self._rebuild_tree)

        sidebar = QWidget()
        sidebar.setObjectName("debugSidebar")
        sidebar_layout = QVBoxLayout(sidebar)
        sidebar_layout.setContentsMargins(6, 6, 6, 6)
        sidebar_layout.addWidget(self._search)
        sidebar_layout.addWidget(self._tree, 1)
        sidebar.setMinimumWidth(220)
        sidebar.setMaximumWidth(340)

        self._title = QLabel("Waiting for trace data")
        self._title.setObjectName("debugTitle")
        self._title.setStyleSheet("font-size: 20px; font-weight: bold;")
        self._stats = QLabel("")
        self._stats.setObjectName("debugStats")
        header = QHBoxLayout()
        header.addWidget(self._title)
        header.addWidget(self._stats, 1)

        self._stack = QStackedWidget()
        self._image = ImagePanel("Waiting for image layer")
        self._point_cloud = PointCloudPanel(point_size=stored_point_size)
        self._info = QLabel("Select a layer")
        self._info.setObjectName("debugInfo")
        self._info.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self._info.setWordWrap(True)
        self._info.setMargin(16)
        self._stack.addWidget(self._image)
        self._stack.addWidget(self._point_cloud)
        self._stack.addWidget(self._info)

        content = QVBoxLayout()
        content.setContentsMargins(6, 6, 6, 6)
        content.addLayout(header)
        content.addWidget(self._stack, 1)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(sidebar)
        layout.addLayout(content, 1)

    def focus_panel(self):
        """Give the panel focus without putting the cursor in the filter."""
        self.setFocus(Qt.FocusReason.OtherFocusReason)

    def reset(self):
        """Clear the displayed trace while a new compute session starts."""
        self._snapshot = None
        self._layers = {}
        self._catalog = {}
        self._tree_signature = None
        self._tree.clear()
        self._title.setText("Waiting for trace data")
        self._stats.setText("")
        self._info.setText("Waiting for compute data")
        self._stack.setCurrentWidget(self._info)

    def set_snapshot(self, snapshot):
        self._snapshot = snapshot
        trace = snapshot.trace
        self._layers = {} if trace is None else dict(trace.layers)
        for name, layer in self._layers.items():
            self._catalog[name] = layer
        if (self._restore_pending and self._restore_layer_name in self._catalog):
            self._selected_name = self._restore_layer_name
            self._restore_pending = False
        signature = tuple(
            (layer.name, layer.display_group, layer.display_label, layer.display_mode)
            for layer in self._catalog.values()
        )
        if signature != self._tree_signature:
            self._tree_signature = signature
            self._rebuild_tree()
        self._render_selected()

    def _rebuild_tree(self):
        current = self._selected_name
        self._tree.blockSignals(True)
        self._tree.clear()
        query = self._search.text().strip().lower()
        visible = [layer for layer in self._catalog.values()
                   if not query or query in layer.name.lower()
                   or query in _friendly_layer_name(layer).lower()
                   or query in layer.stage.lower()]
        groups = {}
        for layer in visible:
            groups.setdefault(layer.display_group or layer.stage, []).append(layer)

        if self._favorites:
            favorite_root = QTreeWidgetItem(self._tree, ["Favorites", ""])
            favorite_root.setData(0, Qt.ItemDataRole.UserRole, "__favorites__")
            favorite_root.setExpanded("__favorites__" not in self._collapsed_groups)
            for layer in visible:
                if layer.name in self._favorites:
                    self._add_layer_item(favorite_root, layer, layer.name in self._layers)

        for group_name in sorted(groups):
            root = QTreeWidgetItem(self._tree, [group_name.title(), ""])
            root.setData(0, Qt.ItemDataRole.UserRole, group_name)
            root.setExpanded(group_name not in self._collapsed_groups)
            for layer in sorted(groups[group_name], key=lambda item: item.name):
                self._add_layer_item(root, layer, layer.name in self._layers)

        if current:
            self._select_tree_name(current)
        self._tree.blockSignals(False)

    def _save_collapsed_groups(self):
        if self._settings is not None:
            self._settings.set(
                "debug_panel", "collapsed_groups", sorted(self._collapsed_groups)
            )
            self._settings.save()

    def _group_collapsed(self, item):
        if item.parent() is None:
            key = item.data(0, Qt.ItemDataRole.UserRole)
            if key:
                self._collapsed_groups.add(str(key))
                self._save_collapsed_groups()

    def _group_expanded(self, item):
        if item.parent() is None:
            key = item.data(0, Qt.ItemDataRole.UserRole)
            if key:
                self._collapsed_groups.discard(str(key))
                self._save_collapsed_groups()

    def _add_layer_item(self, parent, layer, available):
        label = _friendly_layer_name(layer)
        if not available:
            label += " (unavailable)"
        item = QTreeWidgetItem(parent, [label, "★"])
        item.setData(0, Qt.ItemDataRole.UserRole, layer.name)
        item.setToolTip(0, layer.name)
        item.setToolTip(1, "Toggle favorite")
        item.setTextAlignment(1, Qt.AlignmentFlag.AlignCenter)
        item.setForeground(
            1, QColor("#f2c94c" if layer.name in self._favorites else "#c8ced0")
        )
        if not available:
            item.setForeground(0, QColor("#6e7a7d"))

    def _select_tree_name(self, name):
        for index in range(self._tree.topLevelItemCount()):
            root = self._tree.topLevelItem(index)
            for child_index in range(root.childCount()):
                child = root.child(child_index)
                if child.data(0, Qt.ItemDataRole.UserRole) == name:
                    # Do not expand a collapsed group just to restore the
                    # active-row highlight. The collapsed state is user UI
                    # state and must remain authoritative.
                    if root.isExpanded():
                        self._tree.setCurrentItem(child)
                        return


    def _tree_clicked(self, item, column):
        if item.parent() is None:
            # Make the whole group row behave like its caret.
            item.setExpanded(not item.isExpanded())
            self._tree.clearSelection()
            self._tree.setCurrentItem(None)
            if item.isExpanded() and self._selected_name:
                self._select_tree_name(self._selected_name)
            return
        name = item.data(0, Qt.ItemDataRole.UserRole)
        if not name:
            return
        if column == 1:
            if name in self._favorites:
                self._favorites.remove(name)
            else:
                self._favorites.add(name)
            if self._settings is not None:
                self._settings.set("debug_panel", "favorites", sorted(self._favorites))
                self._settings.save()
            self._rebuild_tree()
            return
        self._tree.setCurrentItem(item)
        self._selected_name = name
        self._restore_pending = False
        if self._settings is not None:
            self._settings.set("debug_panel", "last_layer", name)
            self._settings.save()
        self._render_selected()

    def adjust_point_size(self, delta):
        size = self._point_cloud.adjust_point_size(delta)
        if self._settings is not None:
            self._settings.set("debug_panel", "point_size", size)
            self._settings.save()
        return size

    def _render_selected(self):
        if not self._catalog:
            self._title.setText("Tracing unavailable")
            self._stats.setText("Start the screen with a trace-enabled runtime")
            self._info.setText("No compute trace is present in this snapshot.")
            self._stack.setCurrentWidget(self._info)
            return
        if self._selected_name is None:
            preferred = [layer for layer in self._catalog.values()
                         if layer.display_mode == self._initial_display_mode]
            self._selected_name = (preferred[0].name if preferred
                                   else next(iter(self._catalog)))
        layer = self._layers.get(self._selected_name)
        if layer is None:
            layer = self._catalog.get(self._selected_name)
            if layer is None:
                # A tree row is not a layer row. Keep rendering robust if a
                # stale selection arrives during a catalog rebuild.
                self._selected_name = None
                self._render_selected()
                return
            self._title.setText(self._selected_name.rsplit(".", 1)[-1].replace("_", " ").title())
            self._stats.setText("Not present in the current frame")
            self._info.setText(
                f"The selected layer <b>{self._selected_name}</b> was not recorded "
                "for the latest frame. It will return automatically when available."
            )
            self._stack.setCurrentWidget(self._info)
            return
        self._title.setText(_friendly_layer_name(layer))
        self._stats.setText(self._layer_stats(layer))
        if layer.display_mode == TraceDisplayMode.IMAGE:
            image = _trace_image(layer)
            self._image.set_image(image)
            self._stack.setCurrentWidget(self._image)
        elif layer.display_mode == TraceDisplayMode.POINT_CLOUD:
            self._point_cloud.set_trace_layer(
                layer, result=None if self._snapshot is None else self._snapshot.result
            )
            self._stack.setCurrentWidget(self._point_cloud)
        else:
            self._info.setText(self._layer_details(layer))
            self._stack.setCurrentWidget(self._info)

    @staticmethod
    def _layer_stats(layer):
        values = np.asarray(layer.values)
        stats = [f"{values.shape}"]
        if values.size and np.issubdtype(values.dtype, np.number):
            finite = values[np.isfinite(values)] if np.issubdtype(values.dtype, np.floating) else values
            if finite.size:
                stats.extend([f"min {finite.min():.3g}", f"max {finite.max():.3g}"])
        if layer.coordinate_frame:
            stats.append(layer.coordinate_frame)
        if "age_s" in layer.metadata:
            stats.append(f"source age {layer.metadata['age_s']:.2f} s")
        if layer.accepted is not None:
            stats.append(f"accepted {int(np.count_nonzero(layer.accepted))}/{len(layer.accepted)}")
        return "  |  ".join(stats)

    @staticmethod
    def _layer_details(layer):
        values = np.asarray(layer.values)
        lines = [f"<h3>{_friendly_layer_name(layer)}</h3>",
                 f"<p><b>Name:</b> {layer.name}</p>",
                 f"<p><b>Stage:</b> {layer.stage}</p>",
                 f"<p><b>Shape:</b> {values.shape} &nbsp; <b>Type:</b> {values.dtype}</p>",
                 f"<p><b>Mode:</b> {layer.display_mode.value if layer.display_mode else 'info only'}</p>"]
        if layer.coordinate_frame:
            lines.append(f"<p><b>Coordinate frame:</b> {layer.coordinate_frame}</p>")
        if layer.metadata:
            lines.append(f"<p><b>Metadata:</b> {layer.metadata}</p>")
        return "".join(lines)


class TactilePreview(QWidget):
    def __init__(self, svg_path):
        super().__init__()
        self.setObjectName("panel")
        self.renderer = QSvgRenderer(str(svg_path), self)
        self.points = self._read_points(svg_path)
        self.states = (TactileState.OFF,) * 20
        self.rotation = 0
        self.flip_horizontal = False
        self.flip_vertical = False

    @staticmethod
    def _read_points(svg_path):
        return tuple(QPointF(x, y) for x, y in read_grip_points(svg_path))

    def set_frame(self, frame):
        self.states = frame.points
        self.update()

    def set_orientation(self, rotation=0, flip_horizontal=False,
                        flip_vertical=False):
        """Set the screen-only orientation of the grip preview."""
        if rotation not in (0, 90, 180, 270):
            raise ValueError("rotation must be one of 0, 90, 180, or 270")
        self.rotation = rotation
        self.flip_horizontal = bool(flip_horizontal)
        self.flip_vertical = bool(flip_vertical)
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        bounds = QRectF(self.rect()).adjusted(12, 12, -12, -12)
        viewbox = self.renderer.viewBoxF()
        oriented_width, oriented_height = oriented_grip_dimensions(
            viewbox.width(), viewbox.height(), self.rotation
        )
        scale = min(
            bounds.width() / oriented_width,
            bounds.height() / oriented_height,
        )
        render_rect = QRectF(0, 0, viewbox.width() * scale, viewbox.height() * scale)
        render_rect.moveCenter(bounds.center())
        center = render_rect.center()
        a, b, c, d = grip_transform_coefficients(
            self.rotation, self.flip_horizontal, self.flip_vertical
        )
        transform = QTransform(
            a, c, b, d,
            center.x() - a * center.x() - b * center.y(),
            center.y() - c * center.x() - d * center.y(),
        )
        painter.save()
        painter.setWorldTransform(transform, True)
        self.renderer.render(painter, render_rect)
        painter.restore()
        for point, state in zip(self.points, self.states):
            source_point = (
                render_rect.left() + (point.x() - viewbox.left()) * scale,
                render_rect.top() + (point.y() - viewbox.top()) * scale,
            )
            x, y = transform_grip_point(
                source_point, (center.x(), center.y()), self.rotation,
                self.flip_horizontal, self.flip_vertical,
            )
            radius = 18 * scale
            color = {
                TactileState.OFF: QColor("#9C9C9C"),
                TactileState.LOW: QColor("#ff9f1c"),
                TactileState.HIGH: QColor("#003cff"),
            }[state]
            painter.setPen(QPen(QColor("#d1d1d1"), max(1.5, radius * 0.10)))
            painter.setBrush(color)
            painter.drawEllipse(QPointF(x, y), radius, radius)


class InfoPanel(QLabel):
    def __init__(self):
        super().__init__()
        self.setObjectName("panel")
        self.setWordWrap(True)
        self.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        self.setMargin(16)

    def set_output(self, output, audio_error=None):
        lines = [f"<h2>{output.info_title}</h2>"]
        lines.extend(f"<p>{line}</p>" for line in output.info_lines)
        if audio_error:
            lines.append(f"<p><b>Audio error:</b> {audio_error}</p>")
        self.setText("".join(lines))


class StatsPanel(QLabel):
    def __init__(self):
        super().__init__()
        self.setObjectName("footer")
        self.setAlignment(Qt.AlignVCenter | Qt.AlignLeft)
        self.setMargin(8)

    def set_snapshot(self, snapshot):
        stats = snapshot.benchmark
        values = []
        for name in ("capture", "depth", "mapping"):
            mean = stats[name]["mean_ms"]
            values.append(f"{name}: {mean:.1f} ms" if mean is not None else f"{name}: --")
        state = "tracking" if snapshot.obstacle_map.tracking_ok else "tracking lost"
        semantic = getattr(snapshot, "semantic_map", None)
        semantic_objects = len(getattr(semantic, "objects", ()))
        recognition = getattr(semantic, "recognition_status", None)
        recognition_state = getattr(recognition, "status", "disabled")
        values.append(f"recognition: {recognition_state}")
        values.append(f"objects: {semantic_objects}")
        self.setText("  |  ".join(values) +
                     f"  |  {state}  |  frame "
                     f"{snapshot.obstacle_map.integrated_frames}")


class ScreenShell(QMainWindow):
    _VIRTUAL_MOUSE_SENSITIVITY_DEG_PER_PIXEL = 0.15
    _VIRTUAL_ROTATION_MAX_SPEED_DEG_PER_SECOND = 180.0
    _VIRTUAL_WALK_SPEED_MPS = 2.0
    _VIRTUAL_PITCH_BOUNDS_DEG = (-89.0, 89.0)

    def __init__(self, controller, worker, svg_path, hand_input,
                 depth_view="disparity", recording=False, remote_port=None,
                 recording_path=None, recording_options=(), recording_changed=None,
                  remote_token=None, remote_generate_token=True,
                  virtual=False, virtual_pose=None):
        super().__init__()
        self.controller = controller
        self.worker = worker
        self.hand_input = hand_input
        self._recording = bool(recording)
        self._virtual = bool(virtual)
        virtual_pose = virtual_pose or {}
        self._virtual_position = list(virtual_pose.get("position", (0.0, 0.0, -0.5)))
        self._virtual_quaternion = tuple(virtual_pose.get("quaternion", (1.0, 0.0, 0.0, 0.0)))
        virtual_input = virtual_pose.get("input", {})
        if not isinstance(virtual_input, dict):
            raise ValueError("virtual.input must be an object")
        self._virtual_input_mode = str(
            virtual_input.get("mode", "mouse")
        ).strip().lower()
        if self._virtual_input_mode not in ("mouse", "keys"):
            raise ValueError(
                "virtual.input.mode must be either 'mouse' or 'keys'"
            )
        self._virtual_lock_pitch = bool(virtual_input.get("lock_pitch", False))
        raw_pitch_bounds = virtual_input.get(
            "pitch_bounds", self._VIRTUAL_PITCH_BOUNDS_DEG
        )
        if (not isinstance(raw_pitch_bounds, (list, tuple)) or
                len(raw_pitch_bounds) != 2):
            raise ValueError(
                "virtual.input.pitch_bounds must contain two values"
            )
        try:
            self._virtual_mouse_sensitivity = float(virtual_input.get(
                "mouse_sensitivity", self._VIRTUAL_MOUSE_SENSITIVITY_DEG_PER_PIXEL
            ))
            self._virtual_rotation_max_speed = float(virtual_input.get(
                "rotation_max_speed", self._VIRTUAL_ROTATION_MAX_SPEED_DEG_PER_SECOND
            ))
            self._virtual_walk_speed = float(virtual_input.get(
                "walk_speed", self._VIRTUAL_WALK_SPEED_MPS
            ))
            self._virtual_pitch_bounds = tuple(
                float(value) for value in raw_pitch_bounds
            )
        except (TypeError, ValueError) as error:
            raise ValueError(
                "virtual.input.mouse_sensitivity, virtual.input.rotation_max_speed, "
                "virtual.input.walk_speed, and virtual.input.pitch_bounds "
                "must contain numbers"
            ) from error
        if (not np.isfinite(self._virtual_mouse_sensitivity) or
                self._virtual_mouse_sensitivity <= 0):
            raise ValueError("virtual.input.mouse_sensitivity must be positive")
        if (not np.isfinite(self._virtual_rotation_max_speed) or
                self._virtual_rotation_max_speed <= 0):
            raise ValueError("virtual.input.rotation_max_speed must be positive")
        if not np.isfinite(self._virtual_walk_speed) or self._virtual_walk_speed <= 0:
            raise ValueError("virtual.input.walk_speed must be positive")
        if (not np.isfinite(self._virtual_pitch_bounds).all() or
                self._virtual_pitch_bounds[0] > self._virtual_pitch_bounds[1]):
            raise ValueError(
                "virtual.input.pitch_bounds must be finite and ordered low-to-high"
            )
        # Mouse look is deliberately opt-in for each run. The back-tick toggles
        # the capture, so the developer can always get the pointer back to use
        # the rest of the UI.
        self._mouse_locked = False
        self._mouse_anchor = None
        self._warping_mouse = False
        self._virtual_forward = False
        self._virtual_backward = False
        self._virtual_motion_clock = monotonic()
        self._mouse_rotation_clock = None
        self._virtual_pitch_deg = 0.0
        self._recording_path = None if recording_path is None else Path(recording_path).resolve()
        recording_paths = []
        seen_recordings = set()
        for path in recording_options:
            resolved = Path(path).resolve()
            if resolved not in seen_recordings:
                seen_recordings.add(resolved)
                recording_paths.append(resolved)
        self._recording_options = tuple(recording_paths)
        self._recording_changed = recording_changed
        self._changing_recording = False
        self._timeline = PlaybackTimeline(self._recording)
        self._presentations = {}
        self._current_snapshot = None
        self._current_output = None
        self._initial_controller_update = False
        self._follow_head = True
        self._scrubbing = False
        self._replaying_history = False
        self._replay_deadline = None
        self._playback_paused = False
        self.remote_server = None
        self.remote_timer = None
        self._remote_mouse_target = None
        # Child widgets such as the debug tree handle arrow keys themselves
        # after they are clicked.  Filter navigation keys at the application
        # boundary so clicking the debug view cannot steal simulator input.
        self._application = QApplication.instance()
        if self._application is not None:
            self._application.installEventFilter(self)
        self.setWindowTitle("Becker Bearings | tactile lens development UI")
        self.resize(1400, 1000)

        central = QWidget()
        self.setCentralWidget(central)
        layout = QGridLayout(central)
        layout.setSpacing(8)
        self.header = QLabel("Waiting for compute data")
        self.header.setObjectName("header")
        self.header.setAlignment(Qt.AlignVCenter | Qt.AlignLeft)
        self.header.setMargin(12)
        self.tactile = TactilePreview(svg_path)
        self.info = InfoPanel()
        controller.settings.register_scope(
            "debug_panel",
            (
                SettingSpec("favorites", "Debug layer favorites", "json", []),
                SettingSpec("point_size", "Point-cloud point size", "float", 2.0),
                SettingSpec("last_layer", "Last debug layer", "string", ""),
                SettingSpec("collapsed_groups", "Collapsed debug groups", "json", []),
            ),
        )
        self.depth_views = DebugPanel(depth_view, settings=controller.settings)
        # Keep the old attribute available to small integrations that used the
        # disparity panel directly before the tabs were introduced.
        self.disparity = self.depth_views._image
        self.lens_view = ImagePanel(
            "Waiting for lens view", click_handler=self._lens_view_clicked
        )
        self.footer = StatsPanel()
        layout.addWidget(self.header, 0, 0, 1, 2)
        layout.addWidget(self.info, 1, 0)
        layout.addWidget(self.tactile, 1, 1)
        layout.addWidget(self.depth_views, 2, 0)
        layout.addWidget(self.lens_view, 2, 1)
        layout.addWidget(self.footer, 3, 0, 1, 2)
        if self._recording:
            self._playback_bar = QWidget()
            self._playback_bar.setObjectName("playbackBar")
            playback_layout = QHBoxLayout(self._playback_bar)
            playback_layout.setContentsMargins(6, 2, 6, 2)
            playback_layout.addWidget(QLabel("Recording:"))
            self._recording_selector = QComboBox()
            self._recording_selector.setObjectName("recordingSelector")
            self._recording_selector.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            for path in self._recording_options:
                self._recording_selector.addItem(
                    _recording_display_name(path), str(path)
                )
            if self._recording_path is not None:
                current_index = self._recording_selector.findData(str(self._recording_path))
                if current_index < 0:
                    self._recording_selector.addItem(
                        _recording_display_name(self._recording_path),
                        str(self._recording_path),
                    )
                    current_index = self._recording_selector.count() - 1
                self._recording_selector.setCurrentIndex(current_index)
            self._recording_selector.currentIndexChanged[int].connect(
                self._recording_selected
            )
            self._recording_selector.activated[int].connect(
                lambda _index: self._restore_keyboard_focus()
            )
            self._playback_button = QPushButton("Pause")
            self._playback_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            self._playback_button.clicked.connect(self._toggle_playback)
            self._playback_button.clicked.connect(self._restore_keyboard_focus)
            self._playback_slider = QSlider(Qt.Orientation.Horizontal)
            self._playback_slider.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            self._playback_slider.setMinimum(0)
            self._playback_slider.setMaximum(0)
            self._playback_slider.sliderPressed.connect(self._slider_pressed)
            self._playback_slider.sliderReleased.connect(self._slider_released)
            self._playback_slider.sliderReleased.connect(self._restore_keyboard_focus)
            self._playback_slider.valueChanged.connect(self._slider_changed)
            self._playback_status = QLabel("Recording: waiting for frames")
            playback_layout.addWidget(self._recording_selector)
            playback_layout.addWidget(self._playback_button)
            playback_layout.addWidget(self._playback_slider, 1)
            playback_layout.addWidget(self._playback_status)
            layout.addWidget(self._playback_bar, 4, 0, 1, 2)
        layout.setRowStretch(1, 2)
        layout.setRowStretch(2, 3)
        layout.setColumnStretch(0, 2)
        layout.setColumnStretch(1, 1)
        self.setStyleSheet(
            "QMainWindow { background: #101416; color: #eef3f3; }"
            "QLabel#panel, QWidget#panel { background: #20282b; border: 1px solid #506064; }"
            "QLabel#header { background: #263b40; font-size: 20px; }"
            "QLabel#footer { background: #263b40; color: #b9d0d0; }"
            "QWidget#debugPanel { background: #20282b; border: 1px solid #506064; }"
            "QWidget#debugSidebar { background: #171d1f; border-right: 1px solid #506064; }"
            "QTreeWidget#debugLayers { background: #171d1f; color: #d8e5e5; border: 0; font-size: 14px; outline: none; }"
            "QTreeWidget#debugLayers::item { font-size: 14px; border: 0; outline: none; }"
            "QTreeWidget#debugLayers::item:focus { border: 0; outline: none; }"
            "QTreeWidget#debugLayers::item:selected { background: #1679c9; color: white; }"
            "QLineEdit#debugSearch { background: #20282b; color: #eef3f3; border: 1px solid #506064; padding: 6px; font-size: 14px; }"
            "QLabel#debugStats { color: #b9d0d0; }"
            "QLabel#pointCloudHint, QLabel#pointCloudCount { color: #b9d0d0; }"
            "QWidget#playbackBar { background: #263b40; }"
            "QLabel#playbackBar { color: #b9d0d0; }"
            "QComboBox#recordingSelector { background: #20282b; color: #eef3f3; padding: 4px; }"
        )
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._poll)
        self.timer.start(30)
        QTimer.singleShot(0, self.depth_views.focus_panel)
        for sequence, delta in (("[", -1.0), ("-", -1.0),
                                ("]", 1.0), ("=", 1.0), ("+", 1.0)):
            shortcut = QShortcut(QKeySequence(sequence), self)
            shortcut.setContext(Qt.ShortcutContext.WindowShortcut)
            shortcut.activated.connect(lambda delta=delta: self._adjust_point_size(delta))
        if self._recording:
            shortcut = QShortcut(QKeySequence("P"), self)
            shortcut.setContext(Qt.ShortcutContext.WindowShortcut)
            shortcut.activated.connect(self._toggle_playback)
            shortcut = QShortcut(QKeySequence("K"), self)
            shortcut.setContext(Qt.ShortcutContext.WindowShortcut)
            shortcut.activated.connect(self._toggle_playback)
            shortcut = QShortcut(QKeySequence("J"), self)
            shortcut.setContext(Qt.ShortcutContext.WindowShortcut)
            shortcut.activated.connect(self._step_backward)
            shortcut = QShortcut(QKeySequence("L"), self)
            shortcut.setContext(Qt.ShortcutContext.WindowShortcut)
            shortcut.activated.connect(self._step_forward)
        if remote_port is not None:
            self.remote_server = RemoteWindowServer(
                port=remote_port,
                token=remote_token,
                generate_token=remote_generate_token,
                parent=self,
            )
            self.remote_server.command_received.connect(self._handle_remote_command)
            remote_url = self.remote_server.start()
            self.remote_timer = QTimer(self)
            self.remote_timer.timeout.connect(self._publish_remote_frame)
            self.remote_timer.start(100)
            print(f"Remote window: {remote_url}")
            print_qr_code(remote_url)

    def _adjust_point_size(self, delta):
        size = self.depth_views.adjust_point_size(delta)
        debug("ui_point_size size=%s", size)

    def _restore_keyboard_focus(self):
        """Keep playback controls from becoming the keyboard event target."""
        QTimer.singleShot(0, self.depth_views.focus_panel)

    def _publish_remote_frame(self):
        if self.remote_server is None or not self.remote_server.has_client:
            return
        pixmap = self.grab()
        buffer = QBuffer()
        buffer.open(QIODevice.OpenModeFlag.WriteOnly)
        if not pixmap.save(buffer, "JPEG", 75):
            return
        self.remote_server.publish_frame(
            bytes(buffer.data()), self.width(), self.height()
        )

    @staticmethod
    def _remote_mouse_button(button):
        return {
            0: Qt.MouseButton.LeftButton,
            1: Qt.MouseButton.MiddleButton,
            2: Qt.MouseButton.RightButton,
        }.get(int(button), Qt.MouseButton.NoButton)

    @staticmethod
    def _remote_mouse_buttons(buttons):
        buttons = int(buttons or 0)
        result = Qt.MouseButton.NoButton
        if buttons & 1:
            result |= Qt.MouseButton.LeftButton
        if buttons & 2:
            result |= Qt.MouseButton.RightButton
        if buttons & 4:
            result |= Qt.MouseButton.MiddleButton
        return result

    @staticmethod
    def _remote_modifiers(event):
        modifiers = Qt.KeyboardModifier.NoModifier
        if event.get("ctrl"):
            modifiers |= Qt.KeyboardModifier.ControlModifier
        if event.get("alt"):
            modifiers |= Qt.KeyboardModifier.AltModifier
        if event.get("shift"):
            modifiers |= Qt.KeyboardModifier.ShiftModifier
        if event.get("meta"):
            modifiers |= Qt.KeyboardModifier.MetaModifier
        return modifiers

    def _remote_position(self, event):
        x = max(0.0, min(1.0, float(event.get("x", 0.0)))) * self.width()
        y = max(0.0, min(1.0, float(event.get("y", 0.0)))) * self.height()
        return QPointF(x, y)

    def _remote_target(self, position, dragging=False):
        if dragging and self._remote_mouse_target is not None:
            return self._remote_mouse_target
        target = self.childAt(int(position.x()), int(position.y()))
        return target if target is not None else self

    def _send_remote_mouse(self, event):
        kind = event.get("kind")
        position = self._remote_position(event)
        dragging = bool(event.get("buttons", 0)) or kind == "mouse_up"
        target = self._remote_target(position, dragging=dragging)
        local = target.mapFrom(self, position.toPoint())
        local_f = QPointF(local)
        global_f = QPointF(target.mapToGlobal(local))
        buttons = self._remote_mouse_buttons(event.get("buttons", 0))
        button = self._remote_mouse_button(event.get("button", -1))
        event_type = {
            "mouse_down": QEvent.Type.MouseButtonPress,
            "mouse_move": QEvent.Type.MouseMove,
            "mouse_up": QEvent.Type.MouseButtonRelease,
        }.get(kind)
        if event_type is None:
            return
        if kind == "mouse_down":
            buttons |= button
            self._remote_mouse_target = target
        qt_event = QMouseEvent(
            event_type, local_f, global_f, button, buttons,
            Qt.KeyboardModifier.NoModifier,
        )
        QApplication.sendEvent(target, qt_event)
        if kind == "mouse_up":
            self._remote_mouse_target = None

    @staticmethod
    def _remote_key(event):
        code = str(event.get("code", ""))
        keys = {
            "ArrowUp": Qt.Key.Key_Up,
            "ArrowDown": Qt.Key.Key_Down,
            "ArrowLeft": Qt.Key.Key_Left,
            "ArrowRight": Qt.Key.Key_Right,
            "Space": Qt.Key.Key_Space,
            "Enter": Qt.Key.Key_Return,
            "NumpadEnter": Qt.Key.Key_Enter,
            "BracketLeft": Qt.Key.Key_BracketLeft,
            "BracketRight": Qt.Key.Key_BracketRight,
            "Minus": Qt.Key.Key_Minus,
            "Equal": Qt.Key.Key_Equal,
            "Escape": Qt.Key.Key_Escape,
            "Backspace": Qt.Key.Key_Backspace,
            "Tab": Qt.Key.Key_Tab,
            "Delete": Qt.Key.Key_Delete,
            "Backquote": Qt.Key.Key_QuoteLeft,
        }
        if code in keys:
            return keys[code]
        if code.startswith("Key") and len(code) == 4:
            return getattr(Qt.Key, f"Key_{code[-1].upper()}", Qt.Key.Key_unknown)
        if code.startswith("Digit") and len(code) == 6:
            return getattr(Qt.Key, f"Key_{code[-1]}", Qt.Key.Key_unknown)
        return Qt.Key.Key_unknown

    def _send_remote_key(self, event):
        key = self._remote_key(event)
        if key == Qt.Key.Key_unknown:
            return
        target = QApplication.focusWidget()
        if target is None or not self.isAncestorOf(target):
            target = self
        event_type = (QEvent.Type.KeyPress if event.get("kind") == "key_down"
                      else QEvent.Type.KeyRelease)
        qt_event = QKeyEvent(
            event_type, key, self._remote_modifiers(event),
            str(event.get("key", "")), bool(event.get("repeat", False)), 1,
        )
        QApplication.sendEvent(target, qt_event)

    def _send_remote_wheel(self, event):
        position = self._remote_position(event)
        target = self._remote_target(position)
        local = target.mapFrom(self, position.toPoint())
        local_f = QPointF(local)
        global_f = QPointF(target.mapToGlobal(local))
        delta_x = int(float(event.get("delta_x", 0.0)))
        delta_y = int(float(event.get("delta_y", 0.0)))
        qt_event = QWheelEvent(
            local_f, global_f, QPoint(delta_x, delta_y), QPoint(delta_x, delta_y),
            Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier,
            Qt.ScrollPhase.ScrollUpdate, False,
        )
        QApplication.sendEvent(target, qt_event)

    def _toggle_mouse_lock(self, set_to=None):
        if self._virtual_input_mode != "mouse":
            return
        if set_to is not None:
            self._mouse_locked = set_to
        else:
            self._mouse_locked = not self._mouse_locked
        self._virtual_forward = False
        self._virtual_backward = False
        if self._mouse_locked:
            self._mouse_anchor = self.mapToGlobal(self.rect().center())
            self._mouse_rotation_clock = None
            self.setCursor(QCursor(Qt.CursorShape.BlankCursor))
            self.grabMouse()
            QCursor.setPos(self._mouse_anchor)
            debug("virtual_mouse locked=True")
        else:
            self.releaseMouse()
            self.unsetCursor()
            self._mouse_anchor = None
            self._mouse_rotation_clock = None
            debug("virtual_mouse locked=False")

    @staticmethod
    def _virtual_mouse_direction(button):
        # Qt follows the usual mouse convention: XButton2 is the forward
        # thumb button and XButton1 is the rear thumb button.
        if button == getattr(Qt.MouseButton, "XButton2", None):
            return 1
        if button == getattr(Qt.MouseButton, "XButton1", None):
            return -1
        return 0

    def _bounded_virtual_pitch_delta(self, delta):
        if self._virtual_lock_pitch:
            return 0.0
        lower, upper = self._virtual_pitch_bounds
        target = np.clip(self._virtual_pitch_deg + delta, lower, upper)
        return float(target - self._virtual_pitch_deg)

    def _rotate_virtual_from_mouse(self, delta_x, delta_y):
        now = monotonic()
        if self._mouse_rotation_clock is None:
            elapsed = 1.0 / 60.0
        else:
            elapsed = min(max(now - self._mouse_rotation_clock, 0.0), 0.1)
        self._mouse_rotation_clock = now
        if self._virtual_lock_pitch:
            delta_y = 0
        if not delta_x and not delta_y:
            return
        from scipy.spatial.transform import Rotation

        w, x, y, z = self._virtual_quaternion
        rotation = Rotation.from_quat((x, y, z, w))
        turn = delta_x * self._virtual_mouse_sensitivity
        tilt = self._bounded_virtual_pitch_delta(
            -delta_y * self._virtual_mouse_sensitivity
        )
        maximum = self._virtual_rotation_max_speed * elapsed
        requested = np.hypot(turn, tilt)
        if requested > maximum:
            scale = maximum / requested
            turn *= scale
            tilt *= scale
        if turn:
            rotation = Rotation.from_euler("y", turn, degrees=True) * rotation
        if tilt:
            rotation = rotation * Rotation.from_euler("x", tilt, degrees=True)
        self._virtual_pitch_deg += tilt
        x, y, z, w = rotation.as_quat()
        self._virtual_quaternion = (w, x, y, z)
        self.worker.set_pose(self._virtual_position, self._virtual_quaternion)

    def _move_virtual(self, local_direction, distance):
        from scipy.spatial.transform import Rotation

        w, x, y, z = self._virtual_quaternion
        rotation = Rotation.from_quat((x, y, z, w))
        displacement = np.diag((1, -1, -1)) @ rotation.apply(local_direction)
        self._virtual_position = (
            np.asarray(self._virtual_position) + distance * displacement
        ).tolist()
        self.worker.set_pose(self._virtual_position, self._virtual_quaternion)

    def _advance_virtual_mouse_motion(self):
        now = monotonic()
        elapsed = min(max(now - self._virtual_motion_clock, 0.0), 0.1)
        self._virtual_motion_clock = now
        if not self._mouse_locked or self._virtual_input_mode != "mouse":
            return
        direction = int(self._virtual_forward) - int(self._virtual_backward)
        if direction:
            self._move_virtual((0.0, 0.0, float(direction)),
                               elapsed * self._virtual_walk_speed)

    def _handle_virtual_mouse_event(self, event):
        if not self._mouse_locked:
            return False
        event_type = event.type()
        if event_type == QEvent.Type.MouseMove:
            if self._mouse_anchor is None or self._warping_mouse:
                return True
            position = event.globalPosition().toPoint()
            delta = position - self._mouse_anchor
            self._warping_mouse = True
            try:
                QCursor.setPos(self._mouse_anchor)
            finally:
                self._warping_mouse = False
            self._rotate_virtual_from_mouse(delta.x(), delta.y())
            event.accept()
            return True
        if event_type == QEvent.Type.MouseButtonPress:
            direction = self._virtual_mouse_direction(event.button())
            if direction:
                if direction > 0:
                    self._virtual_forward = True
                else:
                    self._virtual_backward = True
                event.accept()
                return True
        elif event_type == QEvent.Type.MouseButtonRelease:
            direction = self._virtual_mouse_direction(event.button())
            if direction:
                if direction > 0:
                    self._virtual_forward = False
                else:
                    self._virtual_backward = False
                event.accept()
                return True
        return False

    def _handle_remote_command(self, command):
        if not isinstance(command, dict) or command.get("type") != "input":
            return
        event = command.get("event")
        if not isinstance(event, dict):
            return
        try:
            kind = event.get("kind")
            if kind in ("mouse_down", "mouse_move", "mouse_up"):
                self._send_remote_mouse(event)
            elif kind in ("key_down", "key_up"):
                self._send_remote_key(event)
            elif kind == "wheel":
                self._send_remote_wheel(event)
        except (TypeError, ValueError, OverflowError):
            debug("remote_input_invalid event=%r", event)

    def _is_best_guess_navigator_active(self):
        return (self._current_output is not None and
                self._current_output.view_mode == "best_guess_navigator")

    def _handle_best_guess_navigation_key(self, key):
        if key is None or not self._is_best_guess_navigator_active():
            return False
        if self._recording and not self._follow_head:
            return True
        if self._current_snapshot is not None:
            self.controller.handle_view_key(self._current_snapshot, key)
        return True

    def keyPressEvent(self, event):
        key = event.key()
        best_guess_key = {
            Qt.Key_W: "w", Qt.Key_A: "a", Qt.Key_S: "s", Qt.Key_D: "d",
        }.get(key)
        if self._handle_best_guess_navigation_key(best_guess_key):
            return
        if (self._virtual and self._virtual_input_mode == "keys" and
                key in (Qt.Key_I, Qt.Key_K, Qt.Key_J, Qt.Key_L,
                        Qt.Key_U, Qt.Key_O, Qt.Key_T, Qt.Key_G)):
            if self._virtual_lock_pitch and key in (Qt.Key_T, Qt.Key_G):
                return
            from scipy.spatial.transform import Rotation

            w, x, y, z = self._virtual_quaternion
            rotation = Rotation.from_quat((x, y, z, w))
            if key in (Qt.Key_U, Qt.Key_O, Qt.Key_T, Qt.Key_G):
                if key in (Qt.Key_U, Qt.Key_O):
                    turn = 5.0 if key == Qt.Key_O else -5.0
                    rotation = Rotation.from_euler("y", turn, degrees=True) * rotation
                else:
                    tilt = self._bounded_virtual_pitch_delta(
                        5.0 if key == Qt.Key_T else -5.0
                    )
                    if not tilt:
                        return
                    rotation = rotation * Rotation.from_euler("x", tilt, degrees=True)
                    self._virtual_pitch_deg += tilt
                x, y, z, w = rotation.as_quat()
                self._virtual_quaternion = (w, x, y, z)
            else:
                local = {Qt.Key_I: (0, 0, 1), Qt.Key_K: (0, 0, -1),
                         Qt.Key_J: (-1, 0, 0), Qt.Key_L: (1, 0, 0)}[key]
                self._move_virtual(local, 0.1)
                return
            self.worker.set_pose(self._virtual_position, self._virtual_quaternion)
            return
        if (self._recording and self.worker.paused and key in (
                Qt.Key_Up, Qt.Key_Down,
                Qt.Key_Space, Qt.Key_Return, Qt.Key_Enter)):
            return
        joystick = 0.0
        # The physical joystick and arrow-key simulator mapping remain unchanged.
        # Arrow keys use screen-navigation semantics, where Up moves toward
        # the previous option and Down moves toward the next option.
        if key == Qt.Key_Up:
            joystick = -1.0
        elif key == Qt.Key_Down:
            joystick = 1.0
        if joystick:
            debug("ui_key_press key=%s joystick=%s", key, joystick)
            self.hand_input.set_state(joystick=joystick)
        elif key in (Qt.Key_Space, Qt.Key_Return, Qt.Key_Enter):
            debug("ui_key_press key=%s button_down=True", key)
            self.hand_input.set_state(button_down=True, button_pressed=True)
        elif key in (Qt.Key_BracketLeft, Qt.Key_Minus):
            size = self.depth_views.adjust_point_size(-1.0)
            debug("ui_key_press point_size=%s", size)
        elif key in (Qt.Key_BracketRight, Qt.Key_Equal, Qt.Key_Plus):
            size = self.depth_views.adjust_point_size(1.0)
            debug("ui_key_press point_size=%s", size)
        else:
            super().keyPressEvent(event)

    def eventFilter(self, watched, event):
        """Keep simulator navigation keys working while child widgets have focus."""
        if (watched is self or
                (isinstance(watched, QWidget) and self.isAncestorOf(watched))):
            if (self._virtual and self._virtual_input_mode == "mouse" and
                    event.type() == QEvent.Type.KeyPress and
                    (event.key() == Qt.Key_QuoteLeft or event.key() == Qt.Key_Escape) and not event.isAutoRepeat()):
                self._toggle_mouse_lock(None if event.key() == Qt.Key_QuoteLeft else False)
                event.accept()
                return True
            if (self._virtual and self._virtual_input_mode == "mouse" and
                    self._handle_virtual_mouse_event(event)):
                return True
            if event.type() == QEvent.Type.KeyPress:
                best_guess_key = {
                    Qt.Key_W: "w", Qt.Key_A: "a", Qt.Key_S: "s", Qt.Key_D: "d",
                }.get(event.key())
                if self._handle_best_guess_navigation_key(best_guess_key):
                    event.accept()
                    return True
            if event.type() == QEvent.Type.KeyPress and event.key() in (
                    Qt.Key_Up, Qt.Key_Down):
                self.keyPressEvent(event)
                event.accept()
                return True
            if (event.type() == QEvent.Type.KeyRelease and
                    event.key() in (Qt.Key_W, Qt.Key_A, Qt.Key_S, Qt.Key_D) and
                    self._is_best_guess_navigator_active()):
                event.accept()
                return True
            if event.type() == QEvent.Type.KeyRelease and event.key() in (
                    Qt.Key_Up, Qt.Key_Down):
                self.keyReleaseEvent(event)
                event.accept()
                return True
        return super().eventFilter(watched, event)

    def _recording_selected(self, index):
        if self._changing_recording:
            return
        selected = self._recording_selector.itemData(index)
        if not selected:
            return
        path = Path(selected).resolve()
        if path == self._recording_path:
            return
        if self._recording_changed is None:
            return
        previous = self._recording_path
        self._changing_recording = True
        try:
            new_worker = self._recording_changed(path)
            if new_worker is None:
                raise RuntimeError("recording restart did not return a compute worker")
            self.worker = new_worker
            self._recording_path = path
            self._recording_selector.blockSignals(True)
            self._recording_selector.setCurrentIndex(index)
            self._recording_selector.blockSignals(False)
            self._reset_recording_display()
        except Exception as error:
            debug("recording_restart_failed path=%s error=%r", path, error)
            self.header.setText(f"Recording error: {error}")
            if previous is not None:
                previous_index = self._recording_selector.findData(str(previous))
                if previous_index >= 0:
                    self._recording_selector.blockSignals(True)
                    self._recording_selector.setCurrentIndex(previous_index)
                    self._recording_selector.blockSignals(False)
        finally:
            self._changing_recording = False

    def _reset_recording_display(self):
        self._timeline = PlaybackTimeline(recording=True)
        self._presentations.clear()
        self._current_snapshot = None
        self._current_output = None
        self._initial_controller_update = False
        self._follow_head = True
        self._scrubbing = False
        self._replaying_history = False
        self._replay_deadline = None
        self._playback_paused = False
        self._clear_hand_input()
        self.header.setText("Waiting for compute data")
        self.info.setText("Waiting for lens output")
        self.tactile.set_frame(TactileFrame.off())
        self.depth_views.reset()
        self.lens_view.set_image(None)
        self.lens_view.setText("Waiting for lens view")
        self.footer.setText("Waiting for compute data")
        self._playback_button.setText("Pause")
        self._playback_status.setText("Recording: waiting for frames")
        self._set_slider_head()

    def _toggle_playback(self):
        if not self._recording:
            return
        if self._replaying_history or not self._playback_paused:
            self._replaying_history = False
            self._replay_deadline = None
            self._timeline.pause()
            self.worker.pause()
            self._playback_paused = True
            self._clear_hand_input()
            self._playback_button.setText("Play")
            return
        if self._timeline.finished and self._timeline.cursor >= self._timeline.high_water:
            self._timeline.pause()
            self._playback_paused = True
            self._playback_button.setText("Play")
            return
        self._playback_paused = False
        if self._timeline.cursor < self._timeline.high_water:
            self._replaying_history = True
            self._timeline.play()
            self._replay_deadline = monotonic()
        else:
            self._timeline.play()
            self.worker.resume()
        self._clear_hand_input()
        self._playback_button.setText("Pause")

    def _slider_pressed(self):
        if not self._recording:
            return
        self._scrubbing = True
        self._replaying_history = False
        self._replay_deadline = None
        self._timeline.pause()
        self.worker.pause()
        self._playback_paused = True
        self._clear_hand_input()
        self._playback_button.setText("Play")

    def _slider_released(self):
        self._scrubbing = False

    def _pause_for_manual_step(self):
        self._replaying_history = False
        self._replay_deadline = None
        self._timeline.pause()
        self.worker.pause()
        self._playback_paused = True
        self._clear_hand_input()
        self._playback_button.setText("Play")

    def _step_backward(self):
        if not self._recording:
            return
        self._pause_for_manual_step()
        if self._timeline.cursor <= 0:
            return
        self._follow_head = False
        self._timeline.seek(self._timeline.cursor - 1)
        self._set_slider_head()
        self._show_history(self._timeline.cursor)

    def _step_forward(self):
        if not self._recording:
            return
        self._pause_for_manual_step()
        if self._timeline.cursor < self._timeline.high_water:
            self._timeline.seek(self._timeline.cursor + 1)
            self._follow_head = self._timeline.cursor >= self._timeline.high_water
            self._set_slider_head()
            self._show_history(self._timeline.cursor)
            return
        # At the high-water mark, ask compute for exactly one new source frame.
        # The worker pauses itself again immediately after that frame.
        self._follow_head = True
        self.worker.step()

    def _slider_changed(self, value):
        if not self._recording or not self.worker.paused:
            return
        if value > self._timeline.high_water:
            return
        self._follow_head = value >= self._timeline.high_water
        self._timeline.seek(value)
        self._show_history(value)

    def _set_slider_head(self):
        if not self._recording:
            return
        self._playback_slider.blockSignals(True)
        self._playback_slider.setMaximum(max(0, self._timeline.high_water))
        self._playback_slider.setValue(max(0, self._timeline.cursor))
        self._playback_slider.blockSignals(False)

    def _show_history(self, index):
        if index < 0 or index > self._timeline.high_water:
            return
        snapshot = self.worker.history_snapshot(index)
        output = self._presentations.get(index, self._current_output)
        if output is None:
            output = self.controller.last_output
        self._set_slider_head()
        self._render_snapshot(snapshot, output, historical=True)

    def _clear_hand_input(self):
        setter = getattr(self.hand_input, "set_state", None)
        if setter is not None:
            setter(joystick=0.0, button_down=False, button_pressed=False)

    def _advance_history_replay(self):
        if not self._recording or not self._replaying_history or self._scrubbing:
            return
        if self._timeline.cursor >= self._timeline.high_water:
            self._replaying_history = False
            self._follow_head = True
            if self._timeline.finished:
                self._timeline.pause()
                self._playback_paused = True
                self._playback_button.setText("Play")
            else:
                self._playback_paused = False
                self.worker.resume()
            return
        now = monotonic()
        if self._replay_deadline is not None and now < self._replay_deadline:
            return
        next_index = self._timeline.cursor + 1
        self._timeline.seek(next_index)
        self._set_slider_head()
        self._show_history(next_index)
        if next_index < self._timeline.high_water:
            current = self.worker.history_metadata(next_index).timestamp_s
            following = self.worker.history_metadata(next_index + 1).timestamp_s
            self._replay_deadline = now + max(0.001, following - current)
        else:
            self._replay_deadline = now

    def _render_snapshot(self, snapshot, output, historical=False):
        self._current_snapshot = snapshot
        self._current_output = output
        self.header.setText(output.header_text or self.controller.audio.current_text or " ")
        manifest = getattr(self.controller.active_lens, "manifest", None)
        if manifest is None:
            self.tactile.set_orientation()
        else:
            self.tactile.set_orientation(
                manifest.grip_rotation,
                manifest.grip_flip_horizontal,
                manifest.grip_flip_vertical,
            )
        self.tactile.set_frame(output.tactile)
        self.info.set_output(output, self.controller.audio.last_error)
        self.depth_views.set_snapshot(snapshot)
        if output.view_mode == "camera":
            self.lens_view.set_image(snapshot.result.gray)
        elif output.view_mode == "disparity":
            self.lens_view.set_image(ImageTools.depth_image(snapshot.result))
        elif output.view_mode == "finger_rays" and output.view_payload is not None:
            self.lens_view.set_image(
                render_finger_rays(
                    snapshot.obstacle_map, output.view_payload,
                    semantic_map=getattr(snapshot, "semantic_map", None),
                ))
        elif (output.view_mode == "best_guess_navigator" and
              output.view_payload is not None):
            self.lens_view.set_image(
                render_best_guess_navigator(
                    snapshot.obstacle_map, output.view_payload,
                    semantic_map=getattr(snapshot, "semantic_map", None),
                ))
        else:
            self.lens_view.set_image(render_map(
                snapshot.obstacle_map,
                semantic_map=getattr(snapshot, "semantic_map", None),
            ))
        self.footer.set_snapshot(snapshot)
        if historical:
            # Historical output is already computed. Send only tactile state;
            # speech must never replay while scrubbing.
            self.controller.tactile.send(output.tactile)
        if self._recording:
            index = self._timeline.cursor
            metadata = self.worker.history_metadata(index)
            self._playback_status.setText(
                f"frame {metadata.source_frame}  |  {metadata.timestamp_s:.2f}s"
                f"  |  newest {self._timeline.high_water}"
            )

    def _lens_view_clicked(self, x_fraction, y_fraction):
        if self._current_snapshot is None or self._current_output is None:
            return
        if self._current_output.view_mode != "best_guess_navigator":
            return
        if self._recording and not self._follow_head:
            return
        self.controller.handle_view_click(
            self._current_snapshot, x_fraction, y_fraction
        )

    def keyReleaseEvent(self, event):
        key = event.key()
        if key in (Qt.Key_Up, Qt.Key_Down):
            debug("ui_key_release key=%s", key)
            self.hand_input.set_state(joystick=0.0)
        elif key in (Qt.Key_Space, Qt.Key_Return, Qt.Key_Enter):
            debug("ui_key_release key=%s button_down=False", key)
            self.hand_input.set_state(button_down=False, button_pressed=False)
        else:
            super().keyReleaseEvent(event)

    def _poll(self):
        if self.worker.error is not None:
            self.header.setText(f"Compute error: {self.worker.error}")
            if not self._recording:
                self.timer.stop()
            return
        self._advance_virtual_mouse_motion()
        self._advance_history_replay()
        index, snapshot = self.worker.latest_record()
        if snapshot is None:
            if self.worker.finished:
                if self._recording:
                    if not self._timeline.finished:
                        self._timeline.mark_finished()
                        self._playback_paused = True
                        self._playback_button.setText("Play")
                        self._playback_status.setText(
                            f"Recording finished at frame {self._timeline.high_water}"
                        )
                else:
                    self.header.setText("Compute finished")
                    self.timer.stop()
            elif (self._current_snapshot is None and
                  not self._initial_controller_update):
                self.controller.update(None, self.hand_input.read())
                self._initial_controller_update = True
            return

        output = self.controller.update(snapshot, self.hand_input.read())
        self._initial_controller_update = True
        if self._recording:
            self._timeline.append(index)
            self._presentations[index] = output
            self._set_slider_head()
            if self._follow_head and not self._replaying_history:
                self._render_snapshot(snapshot, output)
        else:
            self._render_snapshot(snapshot, output)

    def closeEvent(self, event):
        if self._mouse_locked:
            self._toggle_mouse_lock()
        if self._application is not None:
            self._application.removeEventFilter(self)
        self.timer.stop()
        if self.remote_timer is not None:
            self.remote_timer.stop()
        if self.remote_server is not None:
            self.remote_server.stop()
        self.worker.stop()
        self.controller.close()
        self.worker.runtime.finish()
        super().closeEvent(event)
