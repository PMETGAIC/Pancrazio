import unittest
from unittest.mock import MagicMock, call, patch

import cv2
import numpy as np

from acquisition import cam


class TestOpenRGBCamera(unittest.TestCase):
    @patch("acquisition.cam.cv2.VideoCapture")
    def test_returns_none_when_camera_cannot_be_opened(self, mock_video_capture):
        mock_cap = MagicMock()
        mock_cap.isOpened.return_value = False
        mock_video_capture.return_value = mock_cap

        result = cam.open_RGB_camera(cam_h=480, cam_w=640)

        self.assertIsNone(result)
        mock_video_capture.assert_called_once_with(0)
        mock_cap.isOpened.assert_called_once()
        mock_cap.set.assert_not_called()

    @patch("acquisition.cam.cv2.VideoCapture")
    def test_configures_and_returns_capture_when_opened(self, mock_video_capture):
        mock_cap = MagicMock()
        mock_cap.isOpened.return_value = True
        mock_cap.get.side_effect = [1280.0, 720.0, 60.0]
        mock_video_capture.return_value = mock_cap

        result = cam.open_RGB_camera(cam_h=720, cam_w=1280, show_fps=True, max_fps=60)

        self.assertIs(result, mock_cap)
        mock_video_capture.assert_called_once_with(0)
        expected_fourcc = cv2.VideoWriter_fourcc(*"MJPG")
        mock_cap.set.assert_has_calls(
            [
                call(cv2.CAP_PROP_FOURCC, expected_fourcc),
                call(cv2.CAP_PROP_FRAME_WIDTH, 1280),
                call(cv2.CAP_PROP_FRAME_HEIGHT, 720),
                call(cv2.CAP_PROP_FPS, 60),
            ],
            any_order=False,
        )
        self.assertEqual(mock_cap.set.call_count, 4)


class TestDrawMeta(unittest.TestCase):
    def test_draws_overlay_in_bottom_left_and_preserves_shape_dtype(self):
        frame = np.full((480, 640, 3), 100, dtype=np.uint8)
        original_top_right = frame[:50, -50:].copy()

        cam.draw_meta(frame, "640x480 | 30.0 FPS")

        self.assertEqual(frame.shape, (480, 640, 3))
        self.assertEqual(frame.dtype, np.uint8)
        # Top-right area must remain untouched
        np.testing.assert_array_equal(frame[:50, -50:], original_top_right)
        # Bottom-left area must be modified (darkened background and/or text)
        self.assertFalse(np.all(frame[-30:, :150] == 100))

    def test_handles_very_small_frame_without_error(self):
        frame = np.full((12, 12, 3), 80, dtype=np.uint8)

        cam.draw_meta(frame, "12x12 | 0.0 FPS")

        self.assertEqual(frame.shape, (12, 12, 3))
        self.assertEqual(frame.dtype, np.uint8)


class TestStep(unittest.TestCase):
    def setUp(self):
        cam.timestamps.clear()

    def tearDown(self):
        cam.timestamps.clear()

    @patch("acquisition.cam.cv2.imshow")
    @patch("acquisition.cam.draw_meta")
    def test_returns_early_when_read_fails(self, mock_draw_meta, mock_imshow):
        mock_cap = MagicMock()
        mock_cap.read.return_value = (False, None)
        mock_hpe = MagicMock()

        cam.step(mock_cap, mock_hpe)

        self.assertEqual(len(cam.timestamps), 0)
        mock_draw_meta.assert_not_called()
        mock_hpe.predict.assert_not_called()
        mock_imshow.assert_not_called()

    @patch("acquisition.cam.cv2.imshow")
    @patch("acquisition.cam.draw_meta")
    @patch("acquisition.cam.time.perf_counter", return_value=10.0)
    def test_first_frame_reports_zero_fps(
        self, _mock_perf_counter, mock_draw_meta, mock_imshow
    ):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        mock_cap = MagicMock()
        mock_cap.read.return_value = (True, frame)
        mock_hpe = MagicMock()
        mock_hpe.predict.return_value = (frame, None, None)

        cam.step(mock_cap, mock_hpe)

        self.assertEqual(len(cam.timestamps), 1)
        mock_draw_meta.assert_called_once_with(frame, "640x480 | 0.0 FPS")
        mock_hpe.predict.assert_called_once_with(frame=frame)
        mock_imshow.assert_called_once_with("RGB Camera", frame)

    @patch("acquisition.cam.cv2.imshow")
    @patch("acquisition.cam.draw_meta")
    @patch("acquisition.cam.time.perf_counter", side_effect=[1.0, 1.1, 1.2])
    def test_multiple_frames_compute_average_fps(
        self, _mock_perf_counter, mock_draw_meta, mock_imshow
    ):
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        mock_cap = MagicMock()
        mock_cap.read.return_value = (True, frame)
        mock_hpe = MagicMock()
        mock_hpe.predict.return_value = (frame, None, None)

        cam.step(mock_cap, mock_hpe)
        cam.step(mock_cap, mock_hpe)
        cam.step(mock_cap, mock_hpe)

        self.assertEqual(len(cam.timestamps), 3)
        self.assertEqual(
            mock_draw_meta.call_args_list,
            [
                call(frame, "320x240 | 0.0 FPS"),
                call(frame, "320x240 | 10.0 FPS"),
                call(frame, "320x240 | 10.0 FPS"),
            ],
        )
        self.assertEqual(mock_hpe.predict.call_count, 3)
        self.assertEqual(mock_imshow.call_count, 3)

    @patch("acquisition.cam.cv2.imshow")
    @patch("acquisition.cam.draw_meta")
    @patch("acquisition.cam.time.perf_counter", side_effect=[5.0, 5.0])
    def test_identical_timestamps_do_not_divide_by_zero(
        self, _mock_perf_counter, mock_draw_meta, mock_imshow
    ):
        frame = np.zeros((100, 200, 3), dtype=np.uint8)
        mock_cap = MagicMock()
        mock_cap.read.return_value = (True, frame)
        mock_hpe = MagicMock()
        mock_hpe.predict.return_value = (frame, None, None)

        cam.step(mock_cap, mock_hpe)
        cam.step(mock_cap, mock_hpe)

        # (2 - 1) / 1e-6 == 1_000_000.0 FPS
        mock_draw_meta.assert_called_with(frame, "200x100 | 1000000.0 FPS")
        self.assertEqual(mock_hpe.predict.call_count, 2)
        self.assertEqual(mock_imshow.call_count, 2)

    @patch("acquisition.cam.cv2.imshow")
    @patch("acquisition.cam.draw_meta")
    @patch("acquisition.cam.time.perf_counter", return_value=1.0)
    def test_handles_none_hpe_gracefully(
        self, _mock_perf_counter, mock_draw_meta, mock_imshow
    ):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        mock_cap = MagicMock()
        mock_cap.read.return_value = (True, frame)

        cam.step(mock_cap, None)

        self.assertEqual(len(cam.timestamps), 1)
        mock_draw_meta.assert_called_once_with(frame, "640x480 | 0.0 FPS")
        mock_imshow.assert_called_once_with("RGB Camera", frame)


if __name__ == "__main__":
    unittest.main()
