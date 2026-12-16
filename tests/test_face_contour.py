import sys
import types
import unittest
from unittest.mock import patch

import numpy as np

from roop.face_contour import (
    _FACE_OVAL_INDICES, _feather_kernel_size, composite_with_face_contour,
    get_face_contour_alpha,
)
from roop.occlusion import composite_preserving_occlusions


class FaceContourCompositeTests(unittest.TestCase):
    def setUp(self):
        self.original = np.zeros((3, 3, 3), dtype=np.uint8)
        self.swapped = np.full((3, 3, 3), 200, dtype=np.uint8)

    def test_zero_alpha_keeps_original_outside_contour(self):
        result = composite_with_face_contour(self.original, self.swapped, np.zeros((3, 3), dtype=np.float32))
        np.testing.assert_array_equal(result, self.original)

    def test_full_alpha_uses_swap_inside_contour(self):
        result = composite_with_face_contour(self.original, self.swapped, np.full((3, 3), 255, dtype=np.uint8))
        np.testing.assert_array_equal(result, self.swapped)

    def test_soft_alpha_feathers_boundary(self):
        alpha = np.full((3, 3), 0.25, dtype=np.float32)
        result = composite_with_face_contour(self.original, self.swapped, alpha)
        np.testing.assert_array_equal(result, np.full((3, 3, 3), 50, dtype=np.uint8))

    def test_rejects_wrong_alpha_shape(self):
        with self.assertRaises(ValueError):
            composite_with_face_contour(self.original, self.swapped, np.zeros((2, 2), dtype=np.float32))

    def test_feather_kernel_scales_with_face_width_and_is_odd(self):
        self.assertEqual(_feather_kernel_size(200, 0.02), 9)
        self.assertEqual(_feather_kernel_size(5, 0.02), 1)
        self.assertEqual(_feather_kernel_size(200, 0.0), 1)
        self.assertEqual(_feather_kernel_size(200, 1.0), 61)  # ratio clamps to 0.15

    def test_generates_feathered_target_face_oval(self):
        class Point:
            def __init__(self, x, y):
                self.x, self.y = x, y

        class FakeImage:
            def __init__(self, image_format, data):
                self.image_format, self.data = image_format, data

        class FakeLandmarker:
            def detect(self, image):
                return types.SimpleNamespace(face_landmarks=[mesh])

        # Make a complete synthetic mesh whose bounding box matches the target face.
        coords = []
        for index in range(478):
            angle = 2 * np.pi * index / 478
            coords.append(Point(0.5 + 0.3 * np.cos(angle), 0.5 + 0.3 * np.sin(angle)))
        for index, angle in zip(_FACE_OVAL_INDICES, np.linspace(0, 2 * np.pi, len(_FACE_OVAL_INDICES), endpoint=False)):
            coords[index] = Point(0.5 + 0.3 * np.cos(angle), 0.5 + 0.3 * np.sin(angle))
        mesh = coords
        fake_mp = types.SimpleNamespace(
            Image=FakeImage,
            ImageFormat=types.SimpleNamespace(SRGB=1),
        )
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        target = {"bbox": np.asarray([20, 20, 80, 80], dtype=np.float32)}
        with patch.dict(sys.modules, {"mediapipe": fake_mp}), patch(
            "roop.face_contour._get_landmarker", return_value=FakeLandmarker()
        ):
            alpha = get_face_contour_alpha(frame, [target], feather_ratio=0.03)

        self.assertGreater(alpha[50, 50], 0.95)
        self.assertEqual(alpha[0, 0], 0.0)
        self.assertTrue(np.any((alpha > 0.0) & (alpha < 1.0)))

    def test_occlusion_pass_remains_separate_and_overlays_after_face_contour(self):
        face_alpha = np.ones((3, 3), dtype=np.float32)
        occlusion_alpha = np.zeros((3, 3), dtype=np.float32)
        occlusion_alpha[1, 1] = 1.0
        face_limited = composite_with_face_contour(self.original, self.swapped, face_alpha)
        final = composite_preserving_occlusions(self.original, face_limited, occlusion_alpha)
        np.testing.assert_array_equal(final[1, 1], self.original[1, 1])
        np.testing.assert_array_equal(final[0, 0], self.swapped[0, 0])

    def test_falls_back_to_unmasked_swap_when_landmarker_finds_no_face(self):
        class FakeImage:
            def __init__(self, image_format, data):
                self.image_format, self.data = image_format, data

        class FakeLandmarker:
            def detect(self, image):
                return types.SimpleNamespace(face_landmarks=[])

        fake_mp = types.SimpleNamespace(Image=FakeImage, ImageFormat=types.SimpleNamespace(SRGB=1))
        frame = np.zeros((10, 10, 3), dtype=np.uint8)
        target = {"bbox": np.asarray([2, 2, 8, 8], dtype=np.float32)}
        with patch.dict(sys.modules, {"mediapipe": fake_mp}), patch(
            "roop.face_contour._get_landmarker", return_value=FakeLandmarker()
        ):
            alpha = get_face_contour_alpha(frame, [target])
        np.testing.assert_array_equal(alpha, np.ones((10, 10), dtype=np.float32))


if __name__ == '__main__':
    unittest.main()
