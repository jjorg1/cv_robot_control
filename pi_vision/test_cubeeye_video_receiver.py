import unittest

import numpy as np

from pi_vision.cubeeye_video_receiver import decode_point_cloud


class DecodePointCloudTests(unittest.TestCase):
    def test_decodes_network_order_xyz_triples(self):
        expected = np.array(
            [[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]],
            dtype=np.float32,
        )

        decoded = decode_point_cloud(
            expected.astype(">f4").tobytes(),
            width=2,
            height=1,
        )

        np.testing.assert_array_equal(decoded, expected)

    def test_rejects_payload_with_wrong_size(self):
        with self.assertRaisesRegex(ValueError, "point-cloud frame size"):
            decode_point_cloud(b"\x00" * 8, width=1, height=1)


if __name__ == "__main__":
    unittest.main()
