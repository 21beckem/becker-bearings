"""Calibrated, raw stereo images of a persistent scene-generator room."""

from threading import Event, Lock
from copy import deepcopy
import time

import cv2
import numpy as np

from .calibration import load_calibration


# HeadTracker uses X right, Y down, Z forward. The room uses Y up, -Z forward.
_SCENE_FROM_HEAD_WORLD = np.diag([1.0, -1.0, -1.0])


def _rotation_from_wxyz(quaternion):
    q = np.asarray(quaternion, dtype=np.float64)
    if q.shape != (4,) or not np.isfinite(q).all():
        raise ValueError("Quaternion must be four finite values in (w, x, y, z) order")
    length = np.linalg.norm(q)
    if length < 1e-12:
        raise ValueError("Quaternion cannot be zero")
    w, x, y, z = q / length
    return np.array([
        [1 - 2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
        [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)],
    ], dtype=np.float64)


class CameraFeed:
    """Drop-in feed. ``set_pose`` accepts lens-midpoint metres and a wxyz quaternion.

    The quaternion is world-from-head in HeadTracker's convention. It describes
    the person's facing direction; virtual.camera_pitch_offset_deg tilts the
    cameras down from that direction. The calibration alone sets eye geometry.
    """

    def __init__(self, config):
        self._config = config
        self._calibration = load_calibration(config["calibration"])
        c = self._calibration
        required = ("K1", "D1", "K2", "D2", "R", "T", "image_size")
        missing = [key for key in required if key not in c]
        if missing:
            raise ValueError("Virtual camera calibration is missing: " + ", ".join(missing))
        self._size = tuple(int(v) for v in c["image_size"].ravel())
        if len(self._size) != 2 or min(self._size) <= 0:
            raise ValueError("Invalid per-eye calibration image_size")
        if "R1" in c and "R2" in c:
            self._rect_rotations = (c["R1"], c["R2"])
        else:
            self._rect_rotations = cv2.stereoRectify(
                c["K1"], c["D1"], c["K2"], c["D2"], self._size,
                c["R"], c["T"], flags=cv2.CALIB_ZERO_DISPARITY, alpha=0,
            )[:2]
        r1, r2 = self._rect_rotations
        if not np.allclose(r2 @ c["R"], r1, atol=1e-6):
            raise ValueError("Calibration rotations are inconsistent")
        self._baseline_rect = (-r2 @ c["T"].reshape(3)).astype(np.float64)
        if self._baseline_rect[0] <= 0 or np.linalg.norm(self._baseline_rect[1:]) > 1e-4:
            raise ValueError("DepthMapper requires a positive horizontal stereo baseline")
        self._local_rays = tuple(self._pixel_rays(c[f"K{i}"], c[f"D{i}"])
                                 for i in (1, 2))
        virtual = config.get("virtual", {})
        pitch = float(virtual.get("camera_pitch_offset_deg", 0.0))
        if not np.isfinite(pitch) or not -90.0 <= pitch <= 90.0:
            raise ValueError("virtual.camera_pitch_offset_deg must be between -90 and 90")
        angle = np.deg2rad(-pitch)
        cosine, sine = np.cos(angle), np.sin(angle)
        self._camera_from_person = np.array([
            [1.0, 0.0, 0.0],
            [0.0, cosine, -sine],
            [0.0, sine, cosine],
        ])
        self._fps = float(virtual.get("fps", 15.0))
        self._realtime = bool(virtual.get("realtime", True))
        if not np.isfinite(self._fps) or self._fps <= 0:
            raise ValueError("virtual.fps must be positive")
        self._pose_lock = Lock()
        self._person_height = float(virtual.get("person_height", 1.7))
        if not np.isfinite(self._person_height) or self._person_height <= 0:
            raise ValueError("virtual.person_height must be a positive number of metres")
        self._position = np.asarray(virtual.get("position", (0.0, 0.0, -0.5)), np.float64)
        self._rotation = _rotation_from_wxyz(virtual.get("quaternion", (1, 0, 0, 0)))
        if self._position.shape != (3,) or not np.isfinite(self._position).all():
            raise ValueError("Virtual position must contain three finite metres")
        self._position[1] = 0.0
        self._closed = Event()
        self._renderer = None
        self._frame_index = -1
        self._next_at = None

    def _pixel_rays(self, matrix, distortion):
        width, height = self._size
        xx, yy = np.meshgrid(np.arange(width), np.arange(height))
        pixels = np.stack((xx, yy), axis=-1).astype(np.float64).reshape(-1, 1, 2)
        iterative = getattr(cv2, "undistortPointsIter", None)
        if iterative is None:
            points = cv2.undistortPoints(pixels, matrix, distortion)
        else:
            points = iterative(
                pixels, matrix, distortion, None, None,
                (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 50, 1e-12),
            )
        points = points.reshape(height, width, 2)
        projected = cv2.projectPoints(
            np.concatenate((points.reshape(-1, 2), np.ones((width * height, 1))), axis=1),
            np.zeros(3), np.zeros(3), matrix, distortion,
        )[0].reshape(height, width, 2)
        if not np.isfinite(points).all() or np.max(np.abs(projected - pixels.reshape(height, width, 2))) > 0.01:
            raise ValueError("Calibration distortion cannot be inverted to 0.01 pixel")
        return np.concatenate((points, np.ones((height, width, 1))), axis=-1)

    def __enter__(self):
        import open3d as o3d
        from scene_generator import generate_scene

        virtual = self._config.get("virtual", {})
        scene_config = deepcopy(virtual.get("scene") or {})
        # Scene-generator coordinates put the floor at -room.sensor_height_m,
        # while the virtual pose origin is the camera midpoint. Keep those
        # origins coincident so person_height is the actual camera height.
        scene_config.setdefault("room", {})["sensor_height_m"] = self._person_height
        generated_seed = False
        if "seed" in virtual and virtual["seed"] is None:
            scene_config["seed"] = int(np.random.SeedSequence().generate_state(1)[0]) % 2_147_483_647
            generated_seed = True
        elif "seed" in virtual:
            scene_config["seed"] = int(virtual["seed"]) % 2_147_483_647
        elif scene_config.get("seed") is None:
            scene_config["seed"] = int(np.random.SeedSequence().generate_state(1)[0]) % 2_147_483_647
            generated_seed = True
        if generated_seed:
            print(f"Virtual scene seed: {scene_config['seed']} (set virtual.seed to reuse it)")
        self._scene_seed = int(scene_config["seed"])
        scene = generate_scene(scene_config)
        self._scene_parts = tuple(scene.parts)
        self._room_map_base, self._room_map_bounds, self._room_map_scale = self._build_room_map(scene.parts)
        caster = o3d.t.geometry.RaycastingScene()
        parts = {}
        for part in scene.parts:
            identifier = caster.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(part.mesh))
            parts[identifier] = (
                np.asarray(part.mesh.triangle_uvs).reshape(-1, 3, 2),
                np.asarray(part.mesh.textures[0]) if part.mesh.has_textures() else None,
                np.asarray(part.color),
            )
        self._renderer = (o3d, caster, parts)
        self._closed.clear()
        self._frame_index = -1
        self._next_at = time.monotonic()
        return self

    @staticmethod
    def _build_room_map(parts, size=640, margin=28):
        vertices = np.concatenate(
            [np.asarray(part.mesh.vertices, dtype=np.float64) for part in parts], axis=0
        )
        x_min, z_min = vertices[:, [0, 2]].min(axis=0)
        x_max, z_max = vertices[:, [0, 2]].max(axis=0)
        x_min -= 0.25
        x_max += 0.25
        z_min -= 0.25
        z_max += 0.25
        scale = min((size - 2 * margin) / max(x_max - x_min, 1e-9),
                    (size - 2 * margin) / max(z_max - z_min, 1e-9))

        def point(x, z):
            return (int(round(margin + (x - x_min) * scale)),
                    int(round(margin + (z - z_min) * scale)))

        image = np.full((size, size, 3), (35, 35, 35), dtype=np.uint8)
        for part in parts:
            mesh_vertices = np.asarray(part.mesh.vertices, dtype=np.float64)
            triangles = np.asarray(part.mesh.triangles, dtype=np.int32)
            color = tuple(int(np.clip(round(value * 255), 0, 255))
                          for value in reversed(part.color))
            for triangle in triangles:
                corners = np.asarray(
                    [point(mesh_vertices[index, 0], mesh_vertices[index, 2])
                     for index in triangle], dtype=np.int32
                )
                cv2.fillConvexPoly(image, corners, color)
        cv2.rectangle(image, point(x_min + 0.25, z_min + 0.25),
                      point(x_max - 0.25, z_max - 0.25), (220, 220, 220), 2)
        return image, (x_min, x_max, z_min, z_max), scale

    def add_trace(self, trace):
        """Add the room and commanded virtual pose to a compute trace."""
        if trace is None or not trace.enabled or self._renderer is None:
            return
        with self._pose_lock:
            position = self._position.copy()
            world_from_rect = (_SCENE_FROM_HEAD_WORLD @ self._rotation.copy()
                               @ self._camera_from_person)
        image = np.array(self._room_map_base, copy=True)
        x_min, x_max, z_min, z_max = self._room_map_bounds
        scale = self._room_map_scale

        def point(x, z):
            return (int(round(28 + (x - x_min) * scale)),
                    int(round(28 + (z - z_min) * scale)))

        center = point(position[0], position[2])
        forward = world_from_rect[:, 2].copy()
        horizontal = np.array([forward[0], forward[2]], dtype=np.float64)
        length = np.linalg.norm(horizontal)
        if length > 1e-9:
            horizontal /= length
        else:
            horizontal[:] = (0.0, -1.0)
        fov_deg = 46.0
        try:
            fov_deg = np.degrees(2.0 * np.arctan(
                self._size[0] / (2.0 * float(self._calibration["K1"][0, 0]))
            ))
        except (KeyError, TypeError, ValueError, ZeroDivisionError):
            pass
        cv2.circle(image, center, 6, (255, 255, 255), -1)
        line_length = max(1, int(round(0.7 * scale)))
        for offset in (-fov_deg / 2.0, 0.0, fov_deg / 2.0):
            angle = np.radians(offset)
            direction = np.array([
                np.cos(angle) * horizontal[0] - np.sin(angle) * horizontal[1],
                np.sin(angle) * horizontal[0] + np.cos(angle) * horizontal[1],
            ])
            endpoint = (int(round(center[0] + line_length * direction[0])),
                        int(round(center[1] + line_length * direction[1])))
            cv2.line(image, center, endpoint, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(image, "virtual room | white: person and view",
                    (8, image.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (240, 240, 240), 1, cv2.LINE_AA)
        trace.record(
            "virtual.room_top_down", image,
            display_mode="image", stage="virtual",
            display_label="Virtual room top-down", display_group="virtual",
            coordinate_frame="scene_world_xz",
            metadata={"position_m": tuple(float(value) for value in position),
                      "forward_scene": tuple(float(value) for value in forward),
                      "fov_deg": float(fov_deg),
                      "scene_bounds_m": self._room_map_bounds},
        )

    def set_pose(self, position, quaternion):
        p = np.asarray(position, dtype=np.float64)
        rotation = _rotation_from_wxyz(quaternion)
        if p.shape != (3,) or not np.isfinite(p).all():
            raise ValueError("Virtual position must contain three finite metres")
        with self._pose_lock:
            self._position = p.copy()
            self._position[1] = 0.0
            self._rotation = rotation

    @property
    def last_source_frame(self):
        return self._frame_index

    @property
    def scene_seed(self):
        """The seed used for the currently loaded scene."""
        if not hasattr(self, "_scene_seed"):
            raise RuntimeError("Open the virtual CameraFeed before reading scene_seed")
        return self._scene_seed

    def _render_eye(self, origin, rotation, local_rays):
        o3d, caster, parts = self._renderer
        height, width = local_rays.shape[:2]
        directions = local_rays @ rotation.T
        rays = np.empty((height, width, 6), dtype=np.float32)
        rays[..., :3] = origin
        rays[..., 3:] = directions
        hits = caster.cast_rays(o3d.core.Tensor(rays))
        ids = hits["geometry_ids"].numpy()
        triangle_ids = hits["primitive_ids"].numpy()
        weights = hits["primitive_uvs"].numpy()
        image = np.zeros((height, width, 3), dtype=np.uint8)
        for identifier, (uvs, texture, base_color) in parts.items():
            mask = ids == identifier
            if not np.any(mask):
                continue
            if texture is None or len(uvs) == 0:
                image[mask] = np.rint(base_color[::-1] * 255).astype(np.uint8)
                continue
            bary = weights[mask]
            tri_uv = uvs[triangle_ids[mask]]
            uv = ((1 - bary[:, 0] - bary[:, 1])[:, None] * tri_uv[:, 0]
                  + bary[:, :1] * tri_uv[:, 1] + bary[:, 1:] * tri_uv[:, 2])
            u = np.mod(np.floor(uv[:, 0] * texture.shape[1]).astype(int), texture.shape[1])
            v = np.mod(np.floor((1 - uv[:, 1]) * texture.shape[0]).astype(int), texture.shape[0])
            image[mask] = texture[v, u, :3][:, ::-1]
        return image

    def read(self):
        if self._renderer is None or self._closed.is_set():
            raise RuntimeError("Open virtual CameraFeed with a 'with' statement before reading")
        delay = self._next_at - time.monotonic() if self._realtime else 0
        if delay > 0 and self._closed.wait(delay):
            raise RuntimeError("Virtual camera feed is closed")
        with self._pose_lock:
            midpoint = self._position.copy()
            world_from_rect = (_SCENE_FROM_HEAD_WORLD @ self._rotation.copy()
                               @ self._camera_from_person)
        half_baseline = world_from_rect @ (self._baseline_rect * 0.5)
        left = self._render_eye(midpoint - half_baseline,
                                world_from_rect @ self._rect_rotations[0], self._local_rays[0])
        right = self._render_eye(midpoint + half_baseline,
                                 world_from_rect @ self._rect_rotations[1], self._local_rays[1])
        self._frame_index += 1
        self._next_at = max(self._next_at + 1.0 / self._fps, time.monotonic())
        return left, right

    def close(self):
        self._closed.set()

    def __exit__(self, *_):
        self.close()
