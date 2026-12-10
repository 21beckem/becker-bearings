"""Procedural textures for rendering synthetic scenes."""

from __future__ import annotations

import numpy as np


def _smooth_noise(rng: np.random.Generator, size: int, grid: int, passes: int) -> np.ndarray:
    coarse = rng.random((grid, grid))
    repeat = int(np.ceil(size / grid))
    field = np.repeat(np.repeat(coarse, repeat, axis=0), repeat, axis=1)[:size, :size]
    for _ in range(passes):
        field = (
            field
            + np.roll(field, 1, axis=0)
            + np.roll(field, -1, axis=0)
            + np.roll(field, 1, axis=1)
            + np.roll(field, -1, axis=1)
        ) / 5.0
    return field


def create_disparity_texture(
    size: int = 256,
    seed: int = 17,
    *,
    style: str = "random_blocks",
    base_color: tuple[float, float, float] | None = None,
):
    """Return an Open3D image using a selectable disparity-friendly profile."""
    if size < 32:
        raise ValueError("Texture size must be at least 32 pixels.")
    import open3d as o3d

    if style not in {"random_blocks", "natural_speckle"}:
        raise ValueError("Unknown texture style: " + style)
    rng = np.random.default_rng(seed)
    if style == "random_blocks":
        cell = max(4, size // 16)
        cells = rng.choice(
            np.array([28, 228], dtype=np.uint8),
            size=(size // cell + 1, size // cell + 1),
        )
        coarse = np.repeat(np.repeat(cells, cell, axis=0), cell, axis=1)[:size, :size]
        fine = rng.integers(-18, 19, size=(size, size), dtype=np.int16)
        gray = np.clip(coarse.astype(np.int16) + fine, 8, 247).astype(np.uint8)
        rgb = np.repeat(gray[:, :, None], 3, axis=2)
    else:
        # Several smooth noise scales produce organic blobs and grain instead
        # of square cells.  The texture image is also larger in world space
        # when selected by build_geometry, so broad regions do not repeat.
        low = _smooth_noise(rng, size, max(4, size // 32), 5)
        medium = _smooth_noise(rng, size, max(8, size // 8), 3)
        fine = _smooth_noise(rng, size, size // 2, 1)
        value = 0.58 * low + 0.30 * medium + 0.12 * fine
        value = (value - value.min()) / max(value.max() - value.min(), 1e-9)
        base = np.asarray(base_color if base_color is not None else (0.52, 0.42, 0.30))
        variation = 0.55 + 0.75 * value
        tint = np.stack([medium, np.roll(medium, 7, axis=0), np.roll(medium, 13, axis=1)], axis=2)
        rgb = np.clip(base[None, None, :] * variation[:, :, None] + 0.06 * (tint - 0.5), 0.03, 0.97)
        rgb = np.asarray(np.round(rgb * 255), dtype=np.uint8)
    return o3d.geometry.Image(np.ascontiguousarray(rgb))


def _vertex_fallback_colors(
    vertices: np.ndarray,
    scale_m: float,
    seed: int,
    style: str,
    base_color: tuple[float, float, float] | None,
) -> np.ndarray:
    cells = np.floor(vertices / scale_m).astype(np.int64)
    hashed = (cells[:, 0] * 73856093 ^ cells[:, 1] * 19349663 ^ cells[:, 2] * 83492791 ^ int(seed) * 2654435761) & 0xFFFFFFFF
    random_value = ((hashed >> 5) & 255).astype(np.float64) / 255.0
    if style == "natural_speckle":
        base = np.asarray(base_color if base_color is not None else (0.52, 0.42, 0.30))
        return np.clip(base[None, :] * (0.58 + 0.65 * random_value[:, None]), 0.03, 0.97)
    value = 0.12 + ((random_value > 0.5).astype(np.float64) * 0.76)
    return np.repeat(value[:, None], 3, axis=1)


def apply_disparity_texture(
    mesh,
    *,
    texture=None,
    texture_scale_m: float = 0.22,
    seed: int = 17,
    style: str = "random_blocks",
    base_color: tuple[float, float, float] | None = None,
):
    """Apply a selectable texture profile and UVs to an Open3D legacy mesh."""
    if texture_scale_m <= 0:
        raise ValueError("texture_scale_m must be positive.")
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    triangles = np.asarray(mesh.triangles, dtype=np.int32)
    if not len(vertices) or not len(triangles):
        return mesh
    import open3d as o3d

    texture = texture if texture is not None else create_disparity_texture(
        seed=seed, style=style, base_color=base_color
    )
    mesh.textures = [texture]
    mesh.triangle_material_ids = o3d.utility.IntVector(np.zeros(len(triangles), dtype=np.int32))
    tri_vertices = vertices[triangles]
    cross = np.cross(tri_vertices[:, 1] - tri_vertices[:, 0], tri_vertices[:, 2] - tri_vertices[:, 0])
    uv = np.empty((len(triangles), 3, 2), dtype=np.float64)
    for index, (triangle, normal) in enumerate(zip(tri_vertices, np.abs(cross))):
        axis = int(np.argmax(normal))
        projected = triangle[:, (2, 1)] if axis == 0 else triangle[:, (0, 2)] if axis == 1 else triangle[:, (0, 1)]
        if style == "natural_speckle":
            # Avoid a floor or wall dimension landing on an exact integer
            # number of texture spans. Without this, one UV axis can collapse
            # at both edges and make a 2D image look like a 1D stripe pattern.
            angle = 0.31 + (seed % 11) * 0.013
            cosine, sine = np.cos(angle), np.sin(angle)
            projected = projected @ np.asarray([[cosine, -sine], [sine, cosine]])
        uv[index] = np.mod(projected / texture_scale_m + seed * 0.013, 1.0)
    mesh.triangle_uvs = o3d.utility.Vector2dVector(uv.reshape(-1, 2))
    mesh.vertex_colors = o3d.utility.Vector3dVector(
        _vertex_fallback_colors(vertices, texture_scale_m, seed, style, base_color)
    )
    return mesh
