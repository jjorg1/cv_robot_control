import unittest

import numpy as np

from pi_vision.depth_display import measure_mask_depths
from pi_vision.detection_store import DetectionStore


class DetectionStoreTests(unittest.TestCase):
    def test_pawn_uses_all_valid_xy_points_and_signed_centerline_angle(self):
        x_values = np.array([-0.03, -0.01, 0.01, 0.03])
        depths = np.array([0.5, 0.51, 0.6, 0.7])

        for y_offset, expected_angle in ((0.07, 45.0), (-0.07, -135.0)):
            with self.subTest(y_offset=y_offset):
                y_values = y_offset + x_values
                valid_points = np.column_stack(
                    (x_values, -y_values, depths)
                )
                invalid_point = np.array([[10.0, -10.0, np.nan]])
                point_cloud = np.concatenate(
                    (valid_points, invalid_point)
                ).reshape(1, 5, 3)
                detections = {"white_pawn": {}}
                masks = {"white_pawn": np.ones((1, 5), dtype=bool)}

                measured = measure_mask_depths(
                    detections,
                    point_cloud,
                    masks,
                )["white_pawn"]["xyzabc"]

                self.assertAlmostEqual(
                    measured["x"],
                    float(np.mean(x_values)) - 0.005,
                )
                self.assertAlmostEqual(
                    measured["y"],
                    float(np.mean(y_values)) + 0.09,
                )
                self.assertAlmostEqual(measured["c"], expected_angle)

    def test_prefers_instance_inside_camera_circle_after_offsets(self):
        detections = {
            "piece": [
                {"confidence": 0.6},
                {"confidence": 0.99},
            ]
        }
        point_cloud = np.array(
            [[[0.0, 0.1, 1.0], [0.0, 0.0, 1.0]]],
            dtype=np.float32,
        )
        masks = {
            "piece": [
                np.array([[True, False]]),
                np.array([[False, True]]),
            ]
        }

        measured = measure_mask_depths(
            detections,
            point_cloud,
            masks,
        )
        store = DetectionStore()
        store.update(measured)

        selected = store.get_piece("piece")
        self.assertEqual(selected["confidence"], 0.6)
        self.assertAlmostEqual(selected["xyz"]["x"], 0.0)
        self.assertAlmostEqual(selected["xyz"]["y"], 0.0)

    def test_falls_back_to_highest_confidence_when_none_are_in_circle(self):
        store = DetectionStore()
        store.update({
            "piece": [
                {
                    "confidence": 0.6,
                    "xyz": {"x": 0.051, "y": 0.0, "z": 1.0},
                },
                {
                    "confidence": 0.99,
                    "xyz": {"x": 0.0, "y": 0.1, "z": 1.0},
                },
            ]
        })

        self.assertEqual(
            store.get_piece("piece")["confidence"],
            0.99,
        )

    def test_prefers_highest_confidence_within_circular_boundary(self):
        store = DetectionStore()
        store.update({
            "piece": [
                {
                    "confidence": 0.5,
                    "xyz": {"x": 0.03, "y": 0.04, "z": 1.0},
                },
                {
                    "confidence": 0.6,
                    "xyz": {"x": 0.01, "y": 0.01, "z": 1.0},
                },
                {
                    "confidence": 0.99,
                    "xyz": {"x": 0.049, "y": 0.049, "z": 1.0},
                },
            ]
        })

        self.assertEqual(
            store.get_piece("piece")["confidence"],
            0.6,
        )

    def test_keeps_detection_for_two_missing_frames_then_expires(self):
        store = DetectionStore()
        detection = {
            "confidence": 0.9,
            "xyz": {"x": 0.0, "y": 0.0, "z": 1.0},
        }
        store.update({"piece": [detection]})

        store.update({"piece": []})
        self.assertEqual(store.get_piece("piece"), detection)

        store.update({})
        self.assertEqual(store.get_piece("piece"), detection)

        store.update({"piece": []})
        self.assertIsNone(store.get_piece("piece"))

    def test_new_detection_resets_missing_frame_count(self):
        store = DetectionStore()
        detection = {
            "confidence": 0.9,
            "xyz": {"x": 0.0, "y": 0.0, "z": 1.0},
        }
        store.update({"piece": [detection]})
        store.update({})
        store.update({"piece": [detection]})

        store.update({})
        store.update({})
        self.assertEqual(store.get_piece("piece"), detection)


if __name__ == "__main__":
    unittest.main()
