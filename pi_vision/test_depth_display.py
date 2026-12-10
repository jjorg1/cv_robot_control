import unittest

import numpy as np

from pi_vision.display import draw_measurement_areas
from pi_vision.depth_display import (
    measure_detection_depths,
)


class MeasureDetectionDepthsTests(unittest.TestCase):
    def test_uses_max_valid_depth_inside_rotated_area(self):
        depth = np.zeros((40, 40), dtype=np.uint16)
        depth[20, 20] = 300
        depth[20, 25] = 700
        depth[15, 15] = 1200
        detections = {
            "piece": {
                "x": 10,
                "y": 10,
                "angle": 45,
                "confidence": 0.9,
            }
        }

        measured, areas = measure_detection_depths(
            detections,
            depth,
            (20, 20),
            box_size=8,
        )

        self.assertEqual(measured["piece"]["depth"], 700)
        self.assertEqual(areas["piece"].shape, (4, 2))
        self.assertNotIn("depth", detections["piece"])

        display = np.zeros((40, 40, 3), dtype=np.uint8)
        draw_measurement_areas(display, measured, areas, depth.shape)
        self.assertTrue(np.any(display))

    def test_sets_depth_to_none_without_depth_frame_or_valid_samples(self):
        detections = {
            "piece": {"x": 10, "y": 10, "angle": 0},
            "missing": None,
        }

        measured, areas = measure_detection_depths(
            detections,
            None,
            (20, 20),
        )

        self.assertIsNone(measured["piece"]["depth"])
        self.assertIsNone(measured["missing"])
        self.assertEqual(areas, {})

        empty_measurement, areas = measure_detection_depths(
            detections,
            np.zeros((40, 40), dtype=np.uint16),
            (20, 20),
        )
        self.assertIsNone(empty_measurement["piece"]["depth"])
        self.assertIn("piece", areas)


if __name__ == "__main__":
    unittest.main()
