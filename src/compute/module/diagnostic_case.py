"""Export a self-contained, opt-in compute diagnostic case.

This module is deliberately separate from the mapping and display code.  A
case is a copy of already-produced diagnostic data plus the stereo inputs that
produced it; exporting one must not change the normal compute result.
"""

from datetime import datetime
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from .image_tools import ImageTools


SCHEMA_VERSION = 1
CLASSIFICATION_COLORS = np.array([
    (100, 100, 100),  # unknown/rejected
    (45, 190, 75),    # floor
    (235, 45, 45),    # obstacle
    (220, 55, 190),   # danger
    (235, 170, 35),   # far hint
    (84, 130, 161),   # outside map
], dtype=np.uint8)
CLASSIFICATION_LABELS = (
    "unknown/rejected", "floor", "obstacle", "danger", "far hint",
    "outside map",
)


def _jsonable(value):
    """Convert trace/config values into conservative JSON values."""
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _file_sha256(path):
    path = Path(path)
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_image(path, image):
    image = np.asarray(image)
    if image.ndim == 2 and image.dtype != np.uint8:
        finite = np.isfinite(image)
        if finite.any():
            low = float(np.nanmin(image[finite]))
            high = float(np.nanmax(image[finite]))
            image = np.clip((image - low) * 255.0 / max(high - low, 1e-6), 0, 255)
        else:
            image = np.zeros(image.shape, dtype=np.float32)
        image = image.astype(np.uint8)
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    image = np.ascontiguousarray(image)
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Could not write diagnostic image {path}")


def _write_colored_ply(path, points, colors):
    points = np.asarray(points, dtype=np.float32)
    colors = np.asarray(colors, dtype=np.uint8)
    valid = (points.ndim == 2 and points.shape[1] == 3 and
             len(points) == len(colors) and np.isfinite(points).all(axis=1))
    points = points[valid]
    colors = colors[valid]
    dtype = [
        ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
        ("red", "u1"), ("green", "u1"), ("blue", "u1"),
    ]
    vertices = np.empty(len(points), dtype=dtype)
    vertices["x"], vertices["y"], vertices["z"] = points.T
    vertices["red"], vertices["green"], vertices["blue"] = colors.T
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as file:
        file.write((
            "ply\nformat binary_little_endian 1.0\n"
            f"element vertex {len(vertices)}\n"
            "property float x\nproperty float y\nproperty float z\n"
            "property uchar red\nproperty uchar green\nproperty uchar blue\n"
            "end_header\n"
        ).encode("ascii"))
        vertices.tofile(file)


def _trace_arrays(trace, prefix="layer"):
    """Write all array-bearing trace fields to one compressed NPZ archive."""
    arrays = {}
    manifest = {}
    if trace is None:
        return arrays, manifest
    for name, layer in trace.layers.items():
        array_prefix = prefix + "__" + name.replace(".", "__")
        fields = {}
        for field in ("values", "accepted", "rejection_reason", "source_indices",
                      "color_values"):
            value = getattr(layer, field)
            if isinstance(value, np.ndarray):
                key = f"{array_prefix}__{field}"
                arrays[key] = np.asarray(value)
                fields[field] = key
        manifest[name] = {
            "stage": layer.stage,
            "display_mode": (None if layer.display_mode is None
                              else layer.display_mode.value),
            "display_label": layer.display_label,
            "display_group": layer.display_group,
            "coordinate_frame": layer.coordinate_frame,
            "color_max": layer.color_max,
            "metadata": _jsonable(layer.metadata),
            "arrays": fields,
        }
    return arrays, manifest


def _classification_colors(layer):
    codes = np.asarray(layer.color_values, dtype=np.intp)
    codes = np.clip(codes, 0, len(CLASSIFICATION_COLORS) - 1)
    return CLASSIFICATION_COLORS[codes]


def _disparity_colors(layer):
    values = np.asarray(layer.color_values, dtype=np.float32)
    maximum = layer.color_max
    if maximum is None:
        finite = np.isfinite(values)
        maximum = float(np.max(values[finite])) if finite.any() else 1.0
    bgr = ImageTools.disparity_color_map(values.reshape(-1, 1), maximum)[:, 0]
    return bgr[:, ::-1]


def _write_classification_image(path, classified, disparity, crestereo_trace,
                                crestereo_left):
    """Render classifications at their original CREStereo sample pixels."""
    if (classified is None or classified.color_values is None or
            disparity is None or crestereo_trace is None):
        return False
    points_layer = crestereo_trace.get("obstacles.points.camera")
    source_indices = (None if points_layer is None
                      else points_layer.source_indices)
    if source_indices is None:
        return False
    source_indices = np.asarray(source_indices)
    codes = np.asarray(classified.color_values, dtype=np.intp)
    if (source_indices.ndim != 2 or source_indices.shape[1] != 2 or
            len(source_indices) != len(codes)):
        return False

    height, width = np.asarray(disparity.values).shape[:2]
    if crestereo_left is None:
        image = np.full((height, width, 3), (24, 29, 31), dtype=np.uint8)
    else:
        left = np.asarray(crestereo_left)
        if left.ndim == 2:
            left = cv2.cvtColor(left, cv2.COLOR_GRAY2BGR)
        image = cv2.resize(left, (width, height), interpolation=cv2.INTER_AREA)
        image = (image.astype(np.float32) * 0.32).astype(np.uint8)

    colors_bgr = CLASSIFICATION_COLORS[:, ::-1]
    for (row, col), code in zip(source_indices, codes):
        row, col = int(row), int(col)
        if not (0 <= row < height and 0 <= col < width):
            continue
        code = int(np.clip(code, 0, len(colors_bgr) - 1))
        cv2.circle(image, (col, row), 2, tuple(int(v) for v in colors_bgr[code]), -1)

    legend_height = 30 * len(CLASSIFICATION_LABELS) + 8
    canvas = cv2.copyMakeBorder(
        image, 0, legend_height, 0, 0, cv2.BORDER_CONSTANT,
        value=(15, 18, 20),
    )
    for code, label in enumerate(CLASSIFICATION_LABELS):
        y = height + 22 + code * 30
        color = tuple(int(v) for v in colors_bgr[code])
        cv2.rectangle(canvas, (8, y - 14), (24, y + 2), color, -1)
        cv2.putText(canvas, label, (32, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (225, 230, 230), 1, cv2.LINE_AA)
    _write_image(path, canvas)
    return True


def _new_case_directory(root, frame_id):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().astimezone().strftime("%Y-%m-%d_%H%M%S")
    base = root / f"{stamp}_frame-{int(frame_id):06d}"
    candidate = base
    suffix = 2
    while candidate.exists():
        candidate = root / f"{base.name}-{suffix}"
        suffix += 1
    candidate.mkdir()
    return candidate


def export_diagnostic_case(root, *, snapshot, current_left, current_right,
                           crestereo_inputs=None, config=None,
                           source_frame=None, crestereo_trace=None):
    """Export *snapshot* and its stereo inputs, returning the case directory.

    ``crestereo_inputs`` is ``(timestamp_s, left, right)`` for the published
    background result.  It is intentionally separate from the current frame:
    CREStereo work can finish after the OpenCV frame that is displaying it.
    """
    trace = snapshot.trace
    frame_id = 0 if trace is None else trace.frame_id
    case_dir = _new_case_directory(root, frame_id)

    _write_image(case_dir / "left_raw.png", current_left)
    _write_image(case_dir / "right_raw.png", current_right)

    inputs = {
        "current_frame": {
            "left": "left_raw.png",
            "right": "right_raw.png",
            "timestamp_s": float(snapshot.timestamp_s),
            "source_frame": None if source_frame is None else int(source_frame),
        },
    }
    if crestereo_inputs is not None:
        crestereo_timestamp, crestereo_left, crestereo_right = crestereo_inputs
        _write_image(case_dir / "crestereo_left_raw.png", crestereo_left)
        _write_image(case_dir / "crestereo_right_raw.png", crestereo_right)
        inputs["crestereo_source"] = {
            "left": "crestereo_left_raw.png",
            "right": "crestereo_right_raw.png",
            "timestamp_s": float(crestereo_timestamp),
        }

    layers = {} if trace is None else trace.layers
    disparity = layers.get("crestereo.disparity")
    if disparity is not None:
        values = np.asarray(disparity.values)
        image = ImageTools.disparity_color_map(
            values, disparity.metadata.get("max_disparity", disparity.color_max or 1.0))
        image[values <= 0] = (20, 20, 20)
        _write_image(case_dir / "crestereo_disparity.png", image)

    points = layers.get("crestereo.points")
    if points is not None and points.color_values is not None:
        _write_colored_ply(case_dir / "crestereo_point_cloud.ply", points.values,
                           _disparity_colors(points))
    classified = layers.get("crestereo.classified_points")
    classification_image_written = False
    if classified is not None and classified.color_values is not None:
        _write_colored_ply(case_dir / "crestereo_classified_point_cloud.ply",
                           classified.values, _classification_colors(classified))
        classification_image_written = _write_classification_image(
            case_dir / "crestereo_classified_cloud.png", classified, disparity,
            crestereo_trace, None if crestereo_inputs is None
            else crestereo_inputs[1])

    arrays, layer_manifest = _trace_arrays(trace, prefix="display")
    source_layer_manifest = {}
    if crestereo_trace is not None:
        source_arrays, source_layer_manifest = _trace_arrays(
            crestereo_trace, prefix="crestereo")
        arrays.update(source_arrays)
    np.savez_compressed(case_dir / "trace.npz", **arrays)

    effective_config = _jsonable(config or {})
    hashes = {}
    if isinstance(config, dict):
        for label, key in (("calibration", "calibration"), ("crestereo_model", None)):
            path = config.get(key) if key else config.get("depth", {}).get("model")
            if path:
                hashes[label] = {"path": str(path), "sha256": _file_sha256(path)}
    metadata = {
        "schema_version": SCHEMA_VERSION,
        "created_at": datetime.now().astimezone().isoformat(),
        "frame_id": int(frame_id),
        "timestamp_s": float(snapshot.timestamp_s),
        "source_frame": None if source_frame is None else int(source_frame),
        "inputs": inputs,
        "artifacts": {
            "trace": "trace.npz",
            "crestereo_disparity": ("crestereo_disparity.png"
                                     if disparity is not None else None),
            "crestereo_point_cloud": ("crestereo_point_cloud.ply"
                                       if points is not None else None),
            "crestereo_classified_point_cloud": (
                "crestereo_classified_point_cloud.ply"
                if classified is not None else None),
            "crestereo_classified_cloud_image": (
                "crestereo_classified_cloud.png"
                if classification_image_written else None),
        },
        "trace_layers": layer_manifest,
        "crestereo_trace": {
            "frame_id": (None if crestereo_trace is None
                          else int(crestereo_trace.frame_id)),
            "timestamp_s": (None if crestereo_trace is None
                             else float(crestereo_trace.timestamp_s)),
            "layers": source_layer_manifest,
        },
        "file_hashes": hashes,
        "config": effective_config,
        "trace_enabled": trace is not None,
    }
    (case_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    (case_dir / "report.md").write_text(
        "# CREStereo diagnostic case\n\n"
        "Describe what the scene contains and what classification is wrong.\n\n"
        "## Scene\n\n"
        "<!-- What objects are present, and approximately where? -->\n\n"
        "## Expected\n\n"
        "<!-- Which regions should be floor, obstacle, danger, or unknown? -->\n\n"
        "## Observed\n\n"
        "<!-- Which classifications are wrong? Include rough image regions if useful. -->\n",
        encoding="utf-8")
    return case_dir
