"""Image loading, saving, and depth visualization; no windows or capture."""

from pathlib import Path

import cv2
import numpy as np

from .trace import ComputeTrace, RejectionReason


class ImageTools:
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
        values = np.clip(result.disparity * (255 / result.max_disparity), 0, 255).astype(np.uint8)
        image = cv2.applyColorMap(values, cv2.COLORMAP_TURBO)
        weak = result.confidence == 1
        image[weak] = (image[weak] * 0.35).astype(np.uint8)
        image[result.disparity == 0] = (20, 20, 20)
        if trace is not None and trace.enabled:
            trace.record("display.disparity.values", values, stage="display",
                         accepted=result.disparity > 0,
                         rejection_reason=np.where(
                             result.disparity > 0, 0,
                             int(RejectionReason.DISPLAY_ONLY)).astype(np.uint32),
                         coordinate_frame="image")
            trace.record("display.image", image, stage="display",
                         coordinate_frame="image",
                         metadata={"weak_dim_factor": 0.35,
                                   "invalid_color_bgr": (20, 20, 20)})
        return image
