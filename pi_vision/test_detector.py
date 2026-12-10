import unittest
from types import SimpleNamespace

import numpy as np

from pi_vision.detector import Detector


class ArrayWrapper:
    def __init__(self, values):
        self.values = np.asarray(values)

    def cpu(self):
        return self

    def numpy(self):
        return self.values


class Masks:
    def __init__(self, polygons):
        self.xy = polygons

    def __len__(self):
        return len(self.xy)


class DetectorTests(unittest.TestCase):
    def test_returns_all_instances_and_corresponding_masks(self):
        class Model:
            def predict(self, **kwargs):
                _ = kwargs
                result = SimpleNamespace(
                    names={0: "piece"},
                    masks=Masks([
                        np.array([[0, 0], [1, 0], [1, 1], [0, 1]]),
                        np.array([[2, 2], [3, 2], [3, 3], [2, 3]]),
                    ]),
                    boxes=SimpleNamespace(
                        conf=ArrayWrapper([0.6, 0.99]),
                        cls=ArrayWrapper([0, 0]),
                    ),
                )
                return [result]

        detector = Detector.__new__(Detector)
        detector.model = Model()
        detector.confidence = 0.5

        detections, masks = detector.detect(np.zeros((4, 4, 3)))

        self.assertEqual(
            [detection["confidence"] for detection in detections["piece"]],
            [0.6, 0.99],
        )
        self.assertEqual(len(masks["piece"]), 2)
        self.assertTrue(masks["piece"][0][0, 0])
        self.assertTrue(masks["piece"][1][2, 2])


if __name__ == "__main__":
    unittest.main()
