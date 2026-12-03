"""Image loading, saving, and depth visualization; no windows or capture."""

from pathlib import Path

import cv2
import numpy as np

from .trace import ComputeTrace, RejectionReason


class ImageTools:
    @staticmethod
    def disparity_color_map(disparity, max_disparity):
        """Color disparity so near/large disparity is warm red and far is cool blue."""
        values = np.clip(
            np.asarray(disparity) * (255 / max(float(max_disparity), 1e-6)),
            0, 255,
        ).astype(np.uint8)
        return cv2.applyColorMap(values, cv2.COLORMAP_TURBO)

    @staticmethod
    def distance_color_map(distance_m):
        """Color metric distance so close is warm red and far is cool blue."""
        values = np.asarray(distance_m, dtype=np.float64)
        finite = np.isfinite(values)
        indices = np.zeros(values.shape, dtype=np.uint8)
        if finite.any():
            low = float(values[finite].min())
            high = float(values[finite].max())
            normalized = np.clip((values - low) * 255.0 / max(high - low, 1e-6), 0, 255)
            # Turbo's low end is blue and high end is red. Distance increases
            # away from the camera, so invert it to preserve near = red.
            indices[finite] = (255.0 - normalized[finite]).astype(np.uint8)
        return cv2.applyColorMap(indices, cv2.COLORMAP_TURBO)

    @staticmethod
    def load(path):
        """Load an image as uint8 BGR, suitable for DepthMapper.compute()."""
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"Cannot read image: {path}")
        return image

    @staticmethod
    def load_pair(left, right):
        return ImageTools.load(left), ImageTools.load(right)

    @staticmethod
    def save(path, image):
        """Save an image, creating its parent directory when needed."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(path), image):
            raise OSError(f"Cannot save image: {path}")
        return path

    @staticmethod
    def depth_image(result, trace: ComputeTrace | None = None):
        """Color disparity: near is warm, far is cool; weak pixels dim, invalid dark."""
        values = np.clip(
            result.disparity * (255 / max(float(result.max_disparity), 1e-6)),
            0, 255,
        ).astype(np.uint8)
        image = ImageTools.disparity_color_map(result.disparity, result.max_disparity)
        weak = result.confidence == 1
        image[weak] = (image[weak] * 0.35).astype(np.uint8)
        image[result.disparity == 0] = (20, 20, 20)
        if trace is not None and trace.enabled:
            trace.record("display.disparity.values", values, display_mode="image", stage="display",
                         accepted=result.disparity > 0,
                         rejection_reason=np.where(
                             result.disparity > 0, 0,
                             int(RejectionReason.DISPLAY_ONLY)).astype(np.uint32),
                         coordinate_frame="image")
            trace.record("display.image", image, display_mode="image", stage="display",
                         coordinate_frame="image",
                         metadata={"weak_dim_factor": 0.35,
                                   "invalid_color_bgr": (20, 20, 20)})
        return image
