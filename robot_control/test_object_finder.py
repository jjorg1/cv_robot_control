import unittest

from robot_control.object_finder import ObjectFinder


class ObjectFinderDepthTests(unittest.TestCase):
    def test_uses_depth_attached_to_vision_detection(self):
        class ToF:
            def get_reading(self):
                raise AssertionError("Center reading should not be requested")

        finder = ObjectFinder(vision=None, tof=ToF())

        reading = finder.find_depth({"x": 10, "y": 20, "depth": 850})

        self.assertEqual(reading["depth"], 850)
        self.assertEqual(reading["source"], "cubeeye_detection_area")

    def test_does_not_fall_back_to_center_when_detection_depth_is_missing(self):
        class ToF:
            def get_reading(self):
                raise AssertionError("Center reading should not be requested")

        finder = ObjectFinder(vision=None, tof=ToF())

        reading = finder.find_depth({"x": 10, "y": 20, "depth": None})

        self.assertIsNone(reading["depth"])
        self.assertEqual(reading["source"], "cubeeye_detection_area")


if __name__ == "__main__":
    unittest.main()
