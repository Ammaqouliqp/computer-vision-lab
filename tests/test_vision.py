import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np

from main import parse_args, run
from vision import (FaceRegions, LandmarkPreview, apply_affine_transform, clip_box,
                    read_image, render_preview)


class VisionTests(unittest.TestCase):
    def setUp(self):
        self.frame = np.zeros((80, 120, 3), dtype=np.uint8)

    def test_clip(self):
        self.assertEqual(clip_box((-10, -5, 40, 30), 120, 80), (0, 0, 30, 25))
        self.assertIsNone(clip_box((140, 0, 10, 10), 120, 80))

    def test_blank_detection(self):
        self.assertEqual(FaceRegions().detect(self.frame), [])

    def test_preview_keeps_input_and_label(self):
        output = render_preview(self.frame, [(-5, -5, 40, 40)], landmarks=[(10, 10), (-5, 0)])
        self.assertEqual(output.shape, (128, 320, 3))
        self.assertTrue(output[:48].any())
        self.assertTrue(output[48:83, :35].any())
        self.assertFalse(self.frame.any())

    def test_invalid_frame(self):
        for frame in (None, np.zeros((10, 10)), np.zeros((0, 0, 3), dtype=np.uint8)):
            with self.assertRaises(ValueError):
                render_preview(frame, [])

    def test_affine_identity(self):
        points = [(0, 0), (119, 0), (0, 79)]
        frame = np.full((80, 120, 3), 80, dtype=np.uint8)
        np.testing.assert_array_equal(apply_affine_transform(frame, points, points, (120, 80)), frame)

    def test_affine_validation(self):
        valid = [(0, 0), (10, 0), (0, 10)]
        for invalid in ([(0, 0)], [(0, 0), (1, 1), (2, 2)], [(0, 0), (float("nan"), 1), (0, 1)]):
            with self.assertRaises(ValueError):
                apply_affine_transform(self.frame, valid, invalid, (10, 10))
        with self.assertRaises(ValueError):
            apply_affine_transform(self.frame, valid, valid, (0, 10))

    def test_unicode_and_invalid_images(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "تصویر.png"
            ok, data = cv2.imencode(".png", self.frame)
            self.assertTrue(ok)
            data.tofile(path)
            np.testing.assert_array_equal(read_image(path), self.frame)
            path.write_bytes(b"bad")
            with self.assertRaises(ValueError):
                read_image(path)
            path.write_bytes(b"")
            with self.assertRaises(ValueError):
                read_image(path)
            with self.assertRaises(ValueError):
                read_image(path.with_name("missing.png"))

    def test_missing_landmark_model(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                LandmarkPreview(Path(directory) / "missing.dat")


class AppTests(unittest.TestCase):
    def test_explicit_mode(self):
        for args in ([], ["--camera", "-1"], ["--image", "a", "--source", "b"],
                     ["--camera", "0", "--image", "a"]):
            with self.assertRaises(SystemExit):
                parse_args(args)
        self.assertEqual(parse_args(["--image", "a"]).image, "a")

    def test_failed_camera_released(self):
        cap = Mock()
        cap.isOpened.return_value = False
        with patch("main.cv2.destroyAllWindows"):
            with self.assertRaisesRegex(RuntimeError, "unavailable"):
                run(parse_args(["--camera", "0"]), Mock(return_value=cap))
        cap.release.assert_called_once()

    def test_disconnected_camera_released(self):
        cap = Mock()
        cap.isOpened.return_value = True
        cap.read.return_value = (False, None)
        with patch("main.cv2.namedWindow"), patch("main.cv2.destroyAllWindows"):
            with self.assertRaisesRegex(RuntimeError, "stopped"):
                run(parse_args(["--camera", "0"]), Mock(return_value=cap))
        cap.release.assert_called_once()

    def test_still_image_does_not_open_camera(self):
        factory = Mock()
        with patch("main.read_image", return_value=np.zeros((80, 120, 3), dtype=np.uint8)), \
             patch("main.cv2.namedWindow"), patch("main.cv2.imshow") as show, \
             patch("main.cv2.waitKey", return_value=27), patch("main.cv2.destroyAllWindows"):
            self.assertEqual(run(parse_args(["--image", "a"]), factory), 0)
        factory.assert_not_called()
        show.assert_called_once()
