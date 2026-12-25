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
        self.assertEqual(args.target_type, "ee")
        self.assertFalse(args.mirror)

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
            "--target_type",
            "pose",
            "--mirror",
        ]
        with patch("sys.argv", argv):
            args = main.parse_arguments()

        self.assertTrue(args.RGB)
        self.assertFalse(args.depth)
        self.assertEqual(args.max_fps, 60)
        self.assertTrue(args.show_fps)
        self.assertEqual(args.cam_h, 720)
        self.assertEqual(args.cam_w, 1280)
        self.assertEqual(args.target_type, "pose")
        self.assertTrue(args.mirror)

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
    @staticmethod
    def _make_args(**overrides) -> argparse.Namespace:
        defaults = {
            "RGB": True,
            "depth": False,
            "max_fps": 30,
            "show_fps": False,
            "cam_h": 640,
            "cam_w": 480,
            "HPE_mode": "whole_light",
            "device": "cuda",
            "show_skel": True,
            "filter_type": "cheb2",
            "filter_enabled": True,
            "skeleton_plot": False,
            "rec": False,
            "f_path": "./recording",
            "rec_mode": "csv",
            "rec_fps": 15.0,
            "rec_codec": "mp4v",
            "rec_buf": 150,
            "rec_ch": None,
            "System": "none",
            "target_type": "ee",
            "mirror": False,
        }
        defaults.update(overrides)
        return argparse.Namespace(**defaults)

    @patch("main.cv2.destroyAllWindows")
    @patch("main.cv2.waitKey")
    @patch("main.cam.step")
    @patch("main.Recorder")
    @patch("main.HPE_model")
    @patch("main.cam.open_RGB_camera")
    def test_does_nothing_when_rgb_is_false(
        self,
        mock_open_cam,
        mock_hpe_model,
        mock_recorder,
        mock_step,
        mock_wait_key,
        mock_destroy,
    ):
        args = self._make_args(RGB=False, depth=True)

        main.main(args)

        mock_open_cam.assert_not_called()
        mock_hpe_model.assert_not_called()
        mock_recorder.assert_not_called()
        mock_step.assert_not_called()
        mock_wait_key.assert_not_called()
        mock_destroy.assert_not_called()

    @patch("main.cv2.destroyAllWindows")
    @patch("main.cv2.waitKey")
    @patch("main.cam.step")
    @patch("main.Recorder")
    @patch("main.HPE_model")
    @patch("main.cam.open_RGB_camera", return_value=None)
    def test_returns_early_when_camera_fails_to_open(
        self,
        mock_open_cam,
        mock_hpe_model,
        mock_recorder,
        mock_step,
        mock_wait_key,
        mock_destroy,
    ):
        args = self._make_args(max_fps=25, show_fps=True, cam_h=720, cam_w=1280)

        main.main(args)

        mock_open_cam.assert_called_once_with(720, 1280, True, 25)
        mock_hpe_model.assert_not_called()
        mock_recorder.assert_not_called()
        mock_step.assert_not_called()
        mock_wait_key.assert_not_called()
        mock_destroy.assert_not_called()

    @patch("main.cv2.destroyAllWindows")
    @patch("main.cv2.waitKey", side_effect=[0, ord("a"), ord("q")])
    @patch("main.cam.step", return_value=(None, None))
    @patch("main.Recorder")
    @patch("main.HPE_model")
    @patch("main.cam.open_RGB_camera")
    def test_runs_loop_until_q_pressed_and_cleans_up(
        self,
        mock_open_cam,
        mock_hpe_model,
        mock_recorder,
        mock_step,
        mock_wait_key,
        mock_destroy,
    ):
        mock_cap = MagicMock()
        mock_open_cam.return_value = mock_cap
        mock_hpe = mock_hpe_model.return_value
        mock_rec = mock_recorder.return_value
        args = self._make_args(cam_h=480, cam_w=640)

        main.main(args)

        mock_open_cam.assert_called_once_with(480, 640, False, 30)
        mock_hpe_model.assert_called_once_with(
            "whole_light",
            device="cuda",
            backend="onnxruntime",
            draw=True,
            filter_type="cheb2",
            filter_enabled=True,
            skeleton_plot=False,
        )
        mock_recorder.assert_called_once_with(
            filepath=main.DEFAULT_REC_DIR,
            mode="csv",
            channels=["x", "y"],
            fps=15.0,
            codec="mp4v",
            buffer_size=150,
            enabled=False,
            metadata=vars(args),
        )
        mock_rec.start.assert_called_once()
        self.assertEqual(mock_step.call_count, 3)
        mock_step.assert_called_with(mock_cap, mock_hpe, mock_rec)
        self.assertEqual(mock_wait_key.call_count, 3)
        mock_cap.release.assert_called_once()
        mock_destroy.assert_called_once()

    def test_solve_arms_dispatches_pose_and_mirror(self):
        hpe, sim = MagicMock(), MagicMock()
        hpe._arm_pose.return_value = ("u", "f", "R")
        sim.ik_pose.side_effect = ["ql", "qr"]
        kpts, scores = ["k0"], ["s0"]

        ql, qr = main._solve_arms(hpe, sim, kpts, scores, "pose", mirror=True)

        self.assertEqual((ql, qr), ("ql", "qr"))
        hpe._arm_pose.assert_any_call("k0", "right", scores="s0")
        hpe._arm_pose.assert_any_call("k0", "left", scores="s0")
        sim.ik_pose.assert_any_call("left", "u", "f", rot="R", mirror=True)
        sim.ik_pose.assert_any_call("right", "u", "f", rot="R", mirror=True)


if __name__ == "__main__":
    unittest.main()
