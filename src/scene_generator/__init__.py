"""Procedural high-quality room point-cloud generation.

``generate_point_cloud`` is the small detector-facing API. ``generate_scan``
returns the same points with colors, normals, labels, and ground truth.
"""

from .config import GeneratorConfig, ObjectConfig, RoomConfig, ScanConfig, TextureConfig, load_json, resolve_config
from .generator import generate_point_cloud, generate_scan, generate_scene, scan_scene
from .models import ScanResult, SceneObject, SensorInfo, SyntheticScene
from .texture import apply_disparity_texture, create_disparity_texture

__all__ = [
    "GeneratorConfig",
    "ObjectConfig",
    "RoomConfig",
    "ScanConfig",
    "TextureConfig",
    "ScanResult",
    "SceneObject",
    "SensorInfo",
    "SyntheticScene",
    "generate_point_cloud",
    "generate_scan",
    "generate_scene",
    "scan_scene",
    "apply_disparity_texture",
    "create_disparity_texture",
    "load_json",
    "resolve_config",
]

