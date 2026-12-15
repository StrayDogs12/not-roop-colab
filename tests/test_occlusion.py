import unittest

import numpy as np

from roop.occlusion import composite_preserving_occlusions


class OcclusionCompositeTests(unittest.TestCase):
    def setUp(self):
        self.original = np.zeros((2, 2, 3), dtype=np.uint8)
        self.swapped = np.full((2, 2, 3), 200, dtype=np.uint8)

    def test_zero_mask_keeps_swap(self):
        result = composite_preserving_occlusions(self.original, self.swapped, np.zeros((2, 2), dtype=np.float32))
        np.testing.assert_array_equal(result, self.swapped)

    def test_full_mask_keeps_original(self):
        result = composite_preserving_occlusions(self.original, self.swapped, np.full((2, 2), 255, dtype=np.uint8))
        np.testing.assert_array_equal(result, self.original)

    def test_soft_mask_blends(self):
        alpha = np.full((2, 2), 0.5, dtype=np.float32)
        result = composite_preserving_occlusions(self.original, self.swapped, alpha)
        np.testing.assert_array_equal(result, np.full((2, 2, 3), 100, dtype=np.uint8))

    def test_rejects_wrong_mask_shape(self):
        with self.assertRaises(ValueError):
            composite_preserving_occlusions(self.original, self.swapped, np.zeros((1, 1), dtype=np.float32))


if __name__ == '__main__':
    unittest.main()
