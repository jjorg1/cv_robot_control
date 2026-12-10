import unittest
from unittest.mock import patch

import cv2
import numpy as np

from pi_vision.point_cloud_viewer import (
    HEADER_HEIGHT,
    WINDOW_NAME,
    _depth_image,
    measure_point_at,
    show_point_cloud,
)


class MeasurePointAtTests(unittest.TestCase):
    def setUp(self):
        self.calibration = {
            "rvec": np.zeros((3, 1), dtype=np.float32),
            "tvec": np.zeros((3, 1), dtype=np.float32),
            "camera_matrix": np.array(
                [[100.0, 0.0, 50.0], [0.0, 100.0, 40.0], [0.0, 0.0, 1.0]],
                dtype=np.float32,
            ),
            "distortion": np.zeros((5, 1), dtype=np.float32),
        }

    def test_returns_mask_measurement_and_calibrated_pixel(self):
        point_cloud = np.array([[[1.0, 2.0, 4.0]]], dtype=np.float32)

        result = measure_point_at(
            point_cloud,
            x=0,
            y=0,
            calibration=self.calibration,
        )

        self.assertEqual(result["pixel"], (0, 0))
        self.assertEqual(result["measured_xyz"]["x"], 1.0)
        self.assertAlmostEqual(result["measured_xyz"]["y"], 2.085)
        self.assertAlmostEqual(result["measured_xyz"]["z"], 4.1, places=6)
        np.testing.assert_allclose(result["pi_pixel"], (75.0, 90.0))

    def test_returns_no_measurement_for_invalid_point(self):
        point_cloud = np.array([[[np.nan, 2.0, 0.0]]], dtype=np.float32)

        result = measure_point_at(
            point_cloud,
            x=0,
            y=0,
            calibration=self.calibration,
        )

        self.assertIsNone(result["measured_xyz"])
        self.assertIsNone(result["pi_pixel"])

    def test_returns_none_for_out_of_bounds_pixel(self):
        point_cloud = np.zeros((1, 1, 3), dtype=np.float32)

        result = measure_point_at(
            point_cloud,
            x=1,
            y=0,
            calibration=self.calibration,
        )

        self.assertIsNone(result)

    def test_depth_image_colors_valid_depth_and_hides_invalid_points(self):
        point_cloud = np.array(
            [[[0.0, 0.0, 1.0], [0.0, 0.0, 2.0], [np.nan, 0.0, 1.0]]],
            dtype=np.float32,
        )

        image = _depth_image(point_cloud)

        self.assertEqual(image.shape, (1, 3, 3))
        self.assertFalse(np.array_equal(image[0, 0], image[0, 1]))
        np.testing.assert_array_equal(image[0, 2], (0, 0, 0))

    def test_click_selects_and_measures_cloud_point(self):
        point_cloud = np.ones((2, 2, 3), dtype=np.float32)

        class Receiver:
            def get_latest_point_cloud(self):
                return point_cloud.copy()

        receiver = Receiver()
        mouse_callbacks = []
        wait_count = 0

        def wait_key(delay):
            nonlocal wait_count
            _ = delay
            wait_count += 1
            if wait_count == 1:
                mouse_callbacks[0](
                    cv2.EVENT_LBUTTONDOWN,
                    12,
                    HEADER_HEIGHT + 4,
                    0,
                    None,
                )
                return -1
            return ord("q")

        def set_mouse_callback(name, callback):
            _ = name
            mouse_callbacks.append(callback)

        with (
            patch("cv2.namedWindow"),
            patch(
                "cv2.setMouseCallback",
                side_effect=set_mouse_callback,
            ),
            patch("cv2.imshow"),
            patch("cv2.waitKey", side_effect=wait_key),
            patch("cv2.destroyWindow") as destroy_window,
            patch(
                "pi_vision.point_cloud_viewer.measure_point_at",
                wraps=measure_point_at,
            ) as measure,
        ):
            show_point_cloud(receiver, self.calibration)

        self.assertEqual(measure.call_count, 1)
        self.assertEqual(measure.call_args.args[1:3], (1, 0))
        destroy_window.assert_called_once_with(WINDOW_NAME)


if __name__ == "__main__":
    unittest.main()
