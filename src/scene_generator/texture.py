"""Procedural textures for rendering synthetic scenes."""

from __future__ import annotations

import numpy as np


def _smooth_noise(rng: np.random.Generator, size: int, grid: int, passes: int) -> np.ndarray:
    coarse = rng.random((grid, grid))
    # The texture is sampled repeatedly in world space.  Make the coarse
    # field periodic before smoothing so the two texture edges agree when a
    # tile boundary is crossed.
    coarse[-1, :] = coarse[0, :]
    coarse[:, -1] = coarse[:, 0]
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
        cell_count = int(np.ceil(size / cell))
        cells = rng.choice(
            np.array([28, 228], dtype=np.uint8),
            size=(cell_count, cell_count),
        )
        cells[-1, :] = cells[0, :]
        cells[:, -1] = cells[:, 0]
        coarse = np.repeat(np.repeat(cells, cell, axis=0), cell, axis=1)[:size, :size]
        fine = rng.integers(-18, 19, size=(size, size), dtype=np.int16)
        fine[-1, :] = fine[0, :]
        fine[:, -1] = fine[:, 0]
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


def _clip_polygon(
    coordinates: np.ndarray,
    barycentric: np.ndarray,
    axis: int,
    boundary: float,
    keep_greater: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Clip a projected polygon while carrying its original barycentrics."""
    if len(coordinates) == 0:
        return coordinates, barycentric

    result_coordinates: list[np.ndarray] = []
    result_barycentric: list[np.ndarray] = []

    def inside(value: float) -> bool:
        return value >= boundary - 1e-10 if keep_greater else value <= boundary + 1e-10

    for index in range(len(coordinates)):
        next_index = (index + 1) % len(coordinates)
        start = coordinates[index]
        end = coordinates[next_index]
        start_bary = barycentric[index]
        end_bary = barycentric[next_index]
        start_inside = inside(float(start[axis]))
        end_inside = inside(float(end[axis]))

        if start_inside != end_inside:
            denominator = float(end[axis] - start[axis])
            if abs(denominator) > 1e-12:
                fraction = (boundary - float(start[axis])) / denominator
                result_coordinates.append(start + fraction * (end - start))
                result_barycentric.append(start_bary + fraction * (end_bary - start_bary))
        if end_inside:
            result_coordinates.append(end.copy())
            result_barycentric.append(end_bary.copy())

    if not result_coordinates:
        return np.empty((0, 2), dtype=np.float64), np.empty((0, 3), dtype=np.float64)
    return np.asarray(result_coordinates), np.asarray(result_barycentric)


def _split_triangle_at_texture_tiles(
    triangle: np.ndarray,
    projected: np.ndarray,
    texture_scale_m: float,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Return geometry and local UV triangles for one world-space triangle.

    UV wrapping is only safe at a mesh edge.  If a large triangle crosses a
    texture tile boundary, interpolating its wrapped corner UVs makes the
    renderer draw a long diagonal through the texture.  Clipping in projected
    texture coordinates turns every crossing into an actual mesh edge, so
    every output triangle has continuous UVs in one tile.
    """
    scaled = projected / texture_scale_m
    minimum = np.floor(np.min(scaled, axis=0)).astype(int)
    maximum = np.ceil(np.max(scaled, axis=0)).astype(int)
    geometry_triangles: list[np.ndarray] = []
    uv_triangles: list[np.ndarray] = []
    initial_barycentric = np.eye(3, dtype=np.float64)

    for tile_x in range(int(minimum[0]), int(maximum[0])):
        for tile_y in range(int(minimum[1]), int(maximum[1])):
            tile_coordinates = scaled.copy()
            tile_barycentric = initial_barycentric.copy()
            tile_coordinates, tile_barycentric = _clip_polygon(
                tile_coordinates, tile_barycentric, 0, float(tile_x), True
            )
            tile_coordinates, tile_barycentric = _clip_polygon(
                tile_coordinates, tile_barycentric, 0, float(tile_x + 1), False
            )
            tile_coordinates, tile_barycentric = _clip_polygon(
                tile_coordinates, tile_barycentric, 1, float(tile_y), True
            )
            tile_coordinates, tile_barycentric = _clip_polygon(
                tile_coordinates, tile_barycentric, 1, float(tile_y + 1), False
            )
            if len(tile_coordinates) < 3:
                continue

            for index in range(1, len(tile_coordinates) - 1):
                barycentric = tile_barycentric[[0, index, index + 1]]
                geometry_triangles.append(barycentric @ triangle)
                uv = tile_coordinates[[0, index, index + 1]] - np.asarray([tile_x, tile_y])
                uv_triangles.append(np.clip(uv, 0.0, 1.0))

    return geometry_triangles, uv_triangles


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
    mapped_vertices: list[np.ndarray] = []
    mapped_triangles: list[list[int]] = []
    mapped_uv: list[np.ndarray] = []
    for triangle, normal in zip(tri_vertices, np.abs(cross)):
        axis = int(np.argmax(normal))
        projected = triangle[:, (2, 1)] if axis == 0 else triangle[:, (0, 2)] if axis == 1 else triangle[:, (0, 1)]
        if style == "natural_speckle":
            angle = 0.31 + (seed % 11) * 0.013
            cosine, sine = np.cos(angle), np.sin(angle)
            projected = projected @ np.asarray([[cosine, -sine], [sine, cosine]])

        geometry_triangles, uv_triangles = _split_triangle_at_texture_tiles(
            triangle, projected + texture_scale_m * seed * 0.013, texture_scale_m
        )
        for geometry, uv in zip(geometry_triangles, uv_triangles):
            start = len(mapped_vertices)
            mapped_vertices.extend(geometry)
            mapped_triangles.append([start, start + 1, start + 2])
            mapped_uv.append(uv)

    mesh.vertices = o3d.utility.Vector3dVector(np.asarray(mapped_vertices, dtype=np.float64))
    mesh.triangles = o3d.utility.Vector3iVector(np.asarray(mapped_triangles, dtype=np.int32))
    mesh.compute_triangle_normals()
    mesh.triangle_uvs = o3d.utility.Vector2dVector(np.asarray(mapped_uv, dtype=np.float64).reshape(-1, 2))
    mesh.vertex_colors = o3d.utility.Vector3dVector(
        _vertex_fallback_colors(np.asarray(mapped_vertices), texture_scale_m, seed, style, base_color)
    )
    return mesh
