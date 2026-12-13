import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, call, patch

import cv2
import numpy as np

from acquisition import cam
from acquisition.recorder import Recorder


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

    @staticmethod
    def _make_rec(enabled=False, mode="csv", channels=None):
        rec = MagicMock()
        rec.enabled = enabled
        rec.mode = mode
        rec.channels = list(channels or [])
        return rec

    @patch("acquisition.cam.cv2.imshow")
    @patch("acquisition.cam.draw_meta")
    def test_returns_early_when_read_fails(self, mock_draw_meta, mock_imshow):
        mock_cap = MagicMock()
        mock_cap.read.return_value = (False, None)
        mock_hpe = MagicMock(filter_enabled=True)
        mock_rec = self._make_rec()

        cam.step(mock_cap, mock_hpe, mock_rec)

        self.assertEqual(len(cam.timestamps), 0)
        mock_draw_meta.assert_not_called()
        mock_hpe.predict.assert_not_called()
        mock_rec.record.assert_not_called()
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
        mock_hpe = MagicMock(filter_enabled=True)
        mock_hpe.predict.return_value = (frame, None, None)
        mock_rec = self._make_rec()

        cam.step(mock_cap, mock_hpe, mock_rec)

        self.assertEqual(len(cam.timestamps), 1)
        mock_draw_meta.assert_called_once_with(frame, "640x480 | 0.0 FPS")
        mock_hpe.predict.assert_called_once_with(frame=frame)
        mock_rec.record.assert_called_once_with(
            values=None, frame=None, timestamp=10.0, tag=""
        )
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
        mock_hpe = MagicMock(filter_enabled=True)
        mock_hpe.predict.return_value = (frame, None, None)
        mock_rec = self._make_rec()

        cam.step(mock_cap, mock_hpe, mock_rec)
        cam.step(mock_cap, mock_hpe, mock_rec)
        cam.step(mock_cap, mock_hpe, mock_rec)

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
        self.assertEqual(mock_rec.record.call_count, 3)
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
        mock_hpe = MagicMock(filter_enabled=True)
        mock_hpe.predict.return_value = (frame, None, None)
        mock_rec = self._make_rec()

        cam.step(mock_cap, mock_hpe, mock_rec)
        cam.step(mock_cap, mock_hpe, mock_rec)

        # (2 - 1) / 1e-6 == 1_000_000.0 FPS
        mock_draw_meta.assert_called_with(frame, "200x100 | 1000000.0 FPS")
        self.assertEqual(mock_hpe.predict.call_count, 2)
        self.assertEqual(mock_rec.record.call_count, 2)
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
        mock_rec = self._make_rec()

        cam.step(mock_cap, None, mock_rec)

        self.assertEqual(len(cam.timestamps), 1)
        mock_draw_meta.assert_called_once_with(frame, "640x480 | 0.0 FPS")
        mock_rec.record.assert_called_once_with(
            values=None, frame=None, timestamp=1.0, tag=""
        )
        mock_imshow.assert_called_once_with("RGB Camera", frame)

    @patch("acquisition.cam.cv2.imshow")
    @patch("acquisition.cam.draw_meta")
    @patch("acquisition.cam.time.perf_counter", return_value=1.0)
    def test_skips_hpe_predict_when_filter_disabled(
        self, _mock_perf_counter, mock_draw_meta, mock_imshow
    ):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        mock_cap = MagicMock()
        mock_cap.read.return_value = (True, frame)
        mock_hpe = MagicMock(filter_enabled=False)
        mock_rec = self._make_rec()

        cam.step(mock_cap, mock_hpe, mock_rec)

        mock_hpe.predict.assert_not_called()
        mock_draw_meta.assert_called_once_with(frame, "640x480 | 0.0 FPS")
        mock_imshow.assert_called_once_with("RGB Camera", frame)

    @patch("acquisition.cam.cv2.imshow")
    @patch("acquisition.cam.draw_meta")
    @patch("acquisition.cam.time.perf_counter", return_value=2.5)
    def test_records_packed_hpe_values_raw_frame_and_tag_when_recorder_enabled(
        self, _mock_perf_counter, mock_draw_meta, mock_imshow
    ):
        raw = np.full((60, 80, 3), 50, dtype=np.uint8)
        annotated = np.full((60, 80, 3), 200, dtype=np.uint8)
        mock_cap = MagicMock()
        mock_cap.read.return_value = (True, raw)
        mock_hpe = MagicMock(filter_enabled=True)
        mock_hpe.predict.return_value = (
            annotated,
            np.array([[[1.0, 2.0]]]),
            np.array([[0.8]]),
        )
        mock_rec = self._make_rec(enabled=True, mode="both", channels=["x0", "y0", "s0"])

        cam.step(mock_cap, mock_hpe, mock_rec, tag="pose")

        mock_rec.record.assert_called_once()
        kwargs = mock_rec.record.call_args.kwargs
        self.assertEqual(kwargs["values"], [1.0, 2.0, 0.8])
        self.assertEqual(kwargs["timestamp"], 2.5)
        self.assertEqual(kwargs["tag"], "pose")
        np.testing.assert_array_equal(kwargs["frame"], raw)
        self.assertIsNot(kwargs["frame"], raw)
        mock_imshow.assert_called_once_with("RGB Camera", annotated)


class TestRecorder(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root_dir = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_init_raises_on_invalid_mode(self):
        with self.assertRaises(ValueError):
            Recorder(self.root_dir, mode="invalid")

    def test_next_run_id_increments_and_ignores_non_matching_entries(self):
        non_existent = self.root_dir / "missing"
        rec = Recorder(non_existent, prefix="exp")
        self.assertEqual(rec._next_run_id(), "exp_0001")

        (self.root_dir / "run_0001").mkdir()
        (self.root_dir / "run_0005").mkdir()
        (self.root_dir / "run_abc").mkdir()
        (self.root_dir / "other_0099").mkdir()
        (self.root_dir / "run_0099").write_text("not a dir")

        rec_default = Recorder(self.root_dir)
        self.assertEqual(rec_default._next_run_id(), "run_0006")

    def test_disabled_recorder_creates_no_files_and_ignores_calls(self):
        target_dir = self.root_dir / "disabled_runs"
        rec = Recorder(target_dir, mode="both", channels=["a"], enabled=False)

        rec.start()
        rec.record(values=[1.0], frame=np.zeros((10, 10, 3), dtype=np.uint8), tag="t")
        rec.flush()
        rec.stop()

        self.assertFalse(target_dir.exists())
        self.assertIsNone(rec.run_id)
        self.assertIsNone(rec.run_dir)

    def test_start_writes_metadata_and_csv_headers_per_mode(self):
        cases = [
            ("csv", ["t_s", "x", "y", "tag"]),
            ("video", ["t_s", "frame_idx", "tag"]),
            ("both", ["t_s", "frame_idx", "x", "y", "tag"]),
        ]
        for mode, expected_header in cases:
            with self.subTest(mode=mode):
                out_dir = self.root_dir / f"mode_{mode}"
                rec = Recorder(
                    out_dir,
                    mode=mode,
                    channels=["x", "y"],
                    metadata={"subject": "alice", "path": Path("a/b")},
                )
                rec.start()
                rec.stop()

                meta_path = rec.basepath.with_suffix(".meta.json")
                csv_path = rec.basepath.with_suffix(".csv")
                self.assertTrue(meta_path.exists())
                self.assertTrue(csv_path.exists())

                meta = json.loads(meta_path.read_text())
                self.assertEqual(meta["run_id"], "run_0001")
                self.assertIn("created_at", meta)
                self.assertEqual(meta["subject"], "alice")
                self.assertEqual(meta["path"], str(Path("a/b")))

                with csv_path.open("r", newline="") as f:
                    rows = list(csv.reader(f))
                self.assertEqual(rows, [expected_header])

    @patch("acquisition.recorder.time.perf_counter", side_effect=[100.0, 100.5])
    def test_record_csv_mode_handles_values_timestamps_and_buffer_flush(
        self, _mock_perf_counter
    ):
        rec = Recorder(
            self.root_dir, mode="csv", channels=["c1", "c2"], buffer_size=2
        )
        rec.start()

        # Automatic timestamp (100.5 - 100.0 == 0.5) and iterable values
        rec.record(values=[1, 2], tag="first")
        self.assertEqual(len(rec._buf), 1)

        # Explicit timestamp and scalar value triggers auto-flush at buffer_size=2
        rec.record(values=3.5, timestamp=1.25, tag="second")
        self.assertEqual(len(rec._buf), 0)

        # String value is treated as a single scalar, not iterated per char; None -> []
        rec.record(values="abc", timestamp=2.0, tag="third")
        rec.record(values=None, timestamp=3.0)
        rec.stop()

        with rec.basepath.with_suffix(".csv").open("r", newline="") as f:
            rows = list(csv.reader(f))

        self.assertEqual(
            rows,
            [
                ["t_s", "c1", "c2", "tag"],
                ["0.5", "1", "2", "first"],
                ["1.25", "3.5", "second"],
                ["2.0", "abc", "third"],
                ["3.0", ""],
            ],
        )

    def test_record_before_start_and_after_stop_is_ignored(self):
        rec = Recorder(self.root_dir, mode="csv", channels=["x"])
        rec.record(values=[1], timestamp=0.1)
        self.assertEqual(rec._buf, [])

        rec.start()
        rec.stop()
        rec.record(values=[2], timestamp=0.2)
        self.assertEqual(rec._buf, [])

        with rec.basepath.with_suffix(".csv").open("r", newline="") as f:
            rows = list(csv.reader(f))
        self.assertEqual(rows, [["t_s", "x", "tag"]])

    @patch("acquisition.recorder.cv2.VideoWriter")
    def test_record_video_mode_initializes_writer_and_converts_grayscale(
        self, mock_video_writer
    ):
        mock_vid = MagicMock()
        mock_video_writer.return_value = mock_vid

        rec = Recorder(self.root_dir, mode="video", fps=30.0, codec="mp4v")
        rec.start()

        # None frame does not initialize VideoWriter or increment frame_idx
        rec.record(frame=None, timestamp=0.0, tag="dropped")
        mock_video_writer.assert_not_called()

        # First real frame (grayscale 2D) initializes VideoWriter and is converted to BGR
        gray = np.full((24, 32), 128, dtype=np.uint8)
        rec.record(frame=gray, timestamp=0.1, tag="gray")
        expected_fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        mock_video_writer.assert_called_once_with(
            str(rec.basepath.with_suffix(".mp4")), expected_fourcc, 30.0, (32, 24), True
        )
        self.assertEqual(mock_vid.write.call_count, 1)
        written_gray = mock_vid.write.call_args_list[0].args[0]
        self.assertEqual(written_gray.shape, (24, 32, 3))

        # Second frame (BGR 3D) reuses VideoWriter
        bgr = np.zeros((24, 32, 3), dtype=np.uint8)
        rec.record(frame=bgr, timestamp=0.2, tag="bgr")
        self.assertEqual(mock_video_writer.call_count, 1)
        self.assertEqual(mock_vid.write.call_count, 2)
        self.assertIs(mock_vid.write.call_args_list[1].args[0], bgr)

        rec.stop()
        mock_vid.release.assert_called_once()
        self.assertIsNone(rec._vid)

        with rec.basepath.with_suffix(".csv").open("r", newline="") as f:
            rows = list(csv.reader(f))
        self.assertEqual(
            rows,
            [
                ["t_s", "frame_idx", "tag"],
                ["0.0", "", "dropped"],
                ["0.1", "0", "gray"],
                ["0.2", "1", "bgr"],
            ],
        )

    @patch("acquisition.recorder.cv2.VideoWriter")
    def test_record_both_mode_writes_video_and_csv_channels(self, mock_video_writer):
        mock_vid = MagicMock()
        mock_video_writer.return_value = mock_vid

        rec = Recorder(self.root_dir, mode="both", channels=["kp0", "sc0"])
        rec.start()
        frame = np.zeros((16, 20, 3), dtype=np.uint8)
        rec.record(values=[10.0, 0.9], frame=frame, timestamp=0.5, tag="ok")
        rec.stop()

        mock_vid.write.assert_called_once_with(frame)
        mock_vid.release.assert_called_once()

        with rec.basepath.with_suffix(".csv").open("r", newline="") as f:
            rows = list(csv.reader(f))
        self.assertEqual(
            rows,
            [
                ["t_s", "frame_idx", "kp0", "sc0", "tag"],
                ["0.5", "0", "10.0", "0.9", "ok"],
            ],
        )

    @patch("acquisition.recorder.cv2.VideoWriter")
    def test_context_manager_starts_and_stops_even_on_exception(
        self, mock_video_writer
    ):
        mock_vid = MagicMock()
        mock_video_writer.return_value = mock_vid

        with Recorder(self.root_dir, mode="csv", channels=["v"]) as rec:
            rec.record(values=[42], timestamp=1.0)
        self.assertIsNone(rec._file)
        self.assertIsNone(rec._writer)

        with self.assertRaises(RuntimeError):
            with Recorder(self.root_dir, mode="video") as rec_err:
                rec_err.record(
                    frame=np.zeros((8, 8, 3), dtype=np.uint8), timestamp=0.0
                )
                raise RuntimeError("boom")

        self.assertIsNone(rec_err._file)
        self.assertIsNone(rec_err._vid)
        mock_vid.release.assert_called_once()


if __name__ == "__main__":
    unittest.main()
