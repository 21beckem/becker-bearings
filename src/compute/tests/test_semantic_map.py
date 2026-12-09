import math
import unittest
from types import SimpleNamespace

import numpy as np

from compute.module.recognition import ImageDetection
from compute.module.semantic_map import OBJECT_RULES, SemanticObjectMap


def output(frame_id=1, yaw=0.0, confidence=True, timestamp_s=None):
    shape = (20, 20)
    disparity = np.full(shape, 10, np.float32)
    confidence_image = np.full(shape, 2 if confidence else 0, np.uint8)
    q = np.array([
        [0.5, 0, 0, 0],
        [0, 0.5, 0, 0],
        [0, 0, 0, 20],
        [0, 0, 1, 0],
    ], np.float64)
    return SimpleNamespace(
        frame_id=frame_id,
        timestamp_s=float(frame_id if timestamp_s is None else timestamp_s),
        result=SimpleNamespace(
            disparity=disparity, confidence=confidence_image,
            gray=np.zeros(shape, np.uint8), Q=q,
        ),
        floor=SimpleNamespace(
            usable=True, rotation_grav_cam=np.eye(3), height_m=0.0,
        ),
        pose=SimpleNamespace(
            x_m=0.0, z_m=0.0, yaw_rad=yaw, tracking_ok=True,
        ),
        map_epoch=0,
    )


class SemanticMapTests(unittest.TestCase):
    def setUp(self):
        self.semantic = SemanticObjectMap({
            "map": {"min_range_m": 0.5, "max_range_m": 3.0},
            "recognition": {"max_objects": 20, "cone_samples": 9},
        })
        self.chair = ImageDetection("chair", (0, 0, 1000, 1000))

    def test_every_supported_class_has_geometry_and_removal_rules(self):
        self.assertEqual(
            set(OBJECT_RULES),
            {"chair", "door", "table", "stairs-up", "stairs-down",
             "step-up", "step-down", "person", "bag"},
        )
        for rule in OBJECT_RULES.values():
            self.assertGreater(rule.default_length_m, 0)
            self.assertGreater(rule.default_width_m, 0)
            self.assertGreater(rule.typical_height_m, 0)
            self.assertGreater(rule.removal_coverage, 0)
            self.assertLessEqual(rule.removal_coverage, 1)

    def test_display_options_are_carried_into_map_snapshot(self):
        semantic = SemanticObjectMap({
            "map": {"min_range_m": 0.5, "max_range_m": 3.0},
            "recognition": {
                "show_cone": False,
                "label_text_scale": 1.25,
            },
        })
        snapshot = semantic.snapshot()
        self.assertFalse(snapshot.show_cone)
        self.assertEqual(snapshot.label_text_scale, 1.25)

    def test_recognized_object_becomes_persistent_oriented_box(self):
        self.semantic.observe(output(), (self.chair,))
        snapshot = self.semantic.snapshot()
        self.assertEqual(len(snapshot.objects), 1)
        obj = snapshot.objects[0]
        self.assertEqual(obj.name, "chair")
        self.assertEqual(obj.corners().shape, (4, 2))
        self.assertGreater(obj.length_m, 0)
        self.assertGreater(obj.width_m, 0)

    def test_repeated_sighting_updates_instead_of_duplicating(self):
        self.semantic.observe(output(1), (self.chair,))
        first = self.semantic.snapshot().objects[0]
        self.semantic.observe(output(2), (self.chair,))
        second = self.semantic.snapshot().objects[0]
        self.assertEqual(len(self.semantic.snapshot().objects), 1)
        self.assertEqual(first.object_id, second.object_id)
        self.assertEqual(second.observations, 2)

    def test_object_outside_observation_cone_persists_when_absent(self):
        self.semantic.observe(output(1), (self.chair,))
        self.semantic.observe(output(2, yaw=math.pi), ())
        self.assertEqual(len(self.semantic.snapshot().objects), 1)

    def test_absent_object_is_removed_when_cone_covers_it(self):
        self.semantic.observe(output(1), (self.chair,))
        self.semantic.observe(output(2), ())
        snapshot = self.semantic.snapshot()
        self.assertEqual(snapshot.objects, ())
        self.assertEqual(snapshot.removed_objects, 1)

    def test_unprojectable_detection_protects_matching_object_in_view(self):
        self.semantic.observe(output(1), (self.chair,))
        self.semantic.observe(output(2, confidence=False), (self.chair,))
        self.assertEqual(len(self.semantic.snapshot().objects), 1)

    def test_map_epochs_keep_separate_semantic_memories(self):
        self.semantic.observe(output(1), (self.chair,))
        first_id = self.semantic.snapshot().objects[0].object_id
        self.semantic.set_epoch(1)
        self.assertEqual(self.semantic.snapshot().objects, ())
        self.semantic.observe(output(2), (self.chair,))
        self.assertNotEqual(
            self.semantic.snapshot().objects[0].object_id, first_id
        )
        self.semantic.set_epoch(0)
        self.assertEqual(self.semantic.snapshot().objects[0].object_id, first_id)


if __name__ == "__main__":
    unittest.main()
