import argparse
import unittest
from unittest.mock import MagicMock, patch

import main


class TestParseArguments(unittest.TestCase):
    def test_defaults(self):
        with patch("sys.argv", ["main.py"]):
            args = main.parse_arguments()

        self.assertTrue(args.RGB)
        self.assertFalse(args.depth)
        self.assertEqual(args.max_fps, 30)
        self.assertFalse(args.show_fps)
        self.assertEqual(args.cam_h, 640)
        self.assertEqual(args.cam_w, 480)

    def test_custom_camera_parameters(self):
        argv = [
            "main.py",
            "--max_fps",
            "60",
            "--show_fps",
            "--cam_h",
            "720",
            "--cam_w",
            "1280",
        ]
        with patch("sys.argv", argv):
            args = main.parse_arguments()

        self.assertTrue(args.RGB)
        self.assertFalse(args.depth)
        self.assertEqual(args.max_fps, 60)
        self.assertTrue(args.show_fps)
        self.assertEqual(args.cam_h, 720)
        self.assertEqual(args.cam_w, 1280)

    def test_both_rgb_and_depth_enabled_falls_back_to_rgb(self):
        with patch("sys.argv", ["main.py", "--RGB", "1", "--depth", "1"]):
            args = main.parse_arguments()

        self.assertTrue(args.RGB)
        self.assertFalse(args.depth)

    def test_both_rgb_and_depth_disabled_falls_back_to_rgb(self):
        with patch("sys.argv", ["main.py", "--RGB", ""]):
            args = main.parse_arguments()

        self.assertTrue(args.RGB)
        self.assertFalse(args.depth)

    def test_depth_only_mode(self):
        with patch("sys.argv", ["main.py", "--RGB", "", "--depth", "1"]):
            args = main.parse_arguments()

        self.assertFalse(args.RGB)
        self.assertTrue(args.depth)


class TestMain(unittest.TestCase):
    @patch("main.cv2.destroyAllWindows")
    @patch("main.cv2.waitKey")
    @patch("main.step")
    @patch("main.open_RGB_camera")
    def test_does_nothing_when_rgb_is_false(
        self, mock_open_cam, mock_step, mock_wait_key, mock_destroy
    ):
        args = argparse.Namespace(
            RGB=False,
            depth=True,
            max_fps=30,
            show_fps=False,
            cam_h=640,
            cam_w=480,
        )

        main.main(args)

        mock_open_cam.assert_not_called()
        mock_step.assert_not_called()
        mock_wait_key.assert_not_called()
        mock_destroy.assert_not_called()

    @patch("main.cv2.destroyAllWindows")
    @patch("main.cv2.waitKey")
    @patch("main.step")
    @patch("main.open_RGB_camera", return_value=None)
    def test_returns_early_when_camera_fails_to_open(
        self, mock_open_cam, mock_step, mock_wait_key, mock_destroy
    ):
        args = argparse.Namespace(
            RGB=True,
            depth=False,
            max_fps=25,
            show_fps=True,
            cam_h=720,
            cam_w=1280,
        )

        main.main(args)

        mock_open_cam.assert_called_once_with(720, 1280, True, 25)
        mock_step.assert_not_called()
        mock_wait_key.assert_not_called()
        mock_destroy.assert_not_called()

    @patch("main.cv2.destroyAllWindows")
    @patch("main.cv2.waitKey", side_effect=[0, ord("a"), ord("q")])
    @patch("main.step")
    @patch("main.open_RGB_camera")
    def test_runs_loop_until_q_pressed_and_cleans_up(
        self, mock_open_cam, mock_step, mock_wait_key, mock_destroy
    ):
        mock_cap = MagicMock()
        mock_open_cam.return_value = mock_cap
        args = argparse.Namespace(
            RGB=True,
            depth=False,
            max_fps=30,
            show_fps=False,
            cam_h=480,
            cam_w=640,
        )

        main.main(args)

        mock_open_cam.assert_called_once_with(480, 640, False, 30)
        self.assertEqual(mock_step.call_count, 3)
        mock_step.assert_called_with(mock_cap)
        self.assertEqual(mock_wait_key.call_count, 3)
        mock_cap.release.assert_called_once()
        mock_destroy.assert_called_once()


if __name__ == "__main__":
    unittest.main()
