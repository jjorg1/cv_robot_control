import unittest

import numpy as np

from corner_order import (
    checkerboard_inner_corners,
    order_checkerboard_points,
)


class CheckerboardOrderTests(unittest.TestCase):
    def test_inner_corner_coordinates_include_board_margin(self):
        points = checkerboard_inner_corners(
            (7, 7),
            25.4,
            board_margin_mm=25.4,
        )

        self.assertEqual(points.shape, (49, 2))
        np.testing.assert_allclose(points[0], [50.8, 50.8])
        np.testing.assert_allclose(points[6], [203.2, 50.8])
        np.testing.assert_allclose(points[48], [203.2, 203.2])
        np.testing.assert_allclose(points[42], [50.8, 203.2])

    def test_normalizes_all_grid_rotations_and_reflections(self):
        row, column = np.mgrid[0:7, 0:7]
        expected = np.stack(
            (
                100 + 20 * column + 2 * row,
                50 + 18 * row + column,
            ),
            axis=-1,
        ).astype(np.float32)

        for rotation in range(4):
            rotated = np.rot90(expected, rotation)
            for candidate in (rotated, np.fliplr(rotated)):
                with self.subTest(rotation=rotation):
                    actual = order_checkerboard_points(
                        candidate.reshape(-1, 2),
                        (7, 7),
                    )
                    np.testing.assert_array_equal(
                        actual,
                        expected.reshape(-1, 2),
                    )


if __name__ == "__main__":
    unittest.main()
