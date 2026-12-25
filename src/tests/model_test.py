import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from models.pose_estimator import HPE_model


def _make_coco_pose(n_kpts: int = 17, scale: float = 300.0) -> np.ndarray:
    """Create a synthetic front-facing pose at a given pixel-per-meter scale."""
    pts = np.zeros((1, n_kpts, 2), dtype=float)
    cx, cy = 320.0, 200.0
    # Torso: shoulders (5, 6) = 0.40m, hips (11, 12) = 0.30m, shoulder-hip = 0.52m
    torso_dy = np.sqrt(0.52**2 - 0.05**2)
    pts[0, 5] = [cx - 0.20 * scale, cy]
    pts[0, 6] = [cx + 0.20 * scale, cy]
    pts[0, 11] = [cx - 0.15 * scale, cy + torso_dy * scale]
    pts[0, 12] = [cx + 0.15 * scale, cy + torso_dy * scale]
    # Head
    pts[0, 0] = [cx, cy - 0.20 * scale]
    pts[0, 1] = [cx - 0.03 * scale, cy - 0.22 * scale]
    pts[0, 2] = [cx + 0.03 * scale, cy - 0.22 * scale]
    pts[0, 3] = [cx - 0.07 * scale, cy - 0.20 * scale]
    pts[0, 4] = [cx + 0.07 * scale, cy - 0.20 * scale]
    # Left arm: fully extended in image plane (0.30m + 0.26m)
    pts[0, 7] = [pts[0, 5, 0] - 0.30 * scale, cy]
    pts[0, 9] = [pts[0, 7, 0] - 0.26 * scale, cy]
    # Right arm: upper arm fully extended, forearm foreshortened (d_2d = 0.10m < 0.26m)
    pts[0, 8] = [pts[0, 6, 0] + 0.30 * scale, cy]
    pts[0, 10] = [pts[0, 8, 0] + 0.10 * scale, cy]
    # Legs: extended vertically
    pts[0, 13] = [pts[0, 11, 0], pts[0, 11, 1] + 0.43 * scale]
    pts[0, 15] = [pts[0, 13, 0], pts[0, 13, 1] + 0.42 * scale]
    pts[0, 14] = [pts[0, 12, 0], pts[0, 12, 1] + 0.43 * scale]
    pts[0, 16] = [pts[0, 14, 0], pts[0, 14, 1] + 0.42 * scale]
    if n_kpts >= 133:
        pts[0, 17:20] = pts[0, 15] + 2.0
        pts[0, 20:23] = pts[0, 16] + 2.0
        pts[0, 23:91] = pts[0, 0] + 1.0
        pts[0, 91:112] = pts[0, 9] + 1.0
        pts[0, 112:133] = pts[0, 10] + 1.0
    return pts


class TestEstimateZ(unittest.TestCase):
    def _make_model(self, **kwargs) -> HPE_model:
        mock_backend = MagicMock()
        with patch.dict(
            "models.pose_estimator.REGISTRY", {"whole_light": lambda d, b: mock_backend}
        ):
            return HPE_model(mode="whole_light", **kwargs)

    def test_empty_keypoints_returns_empty_3d(self):
        model = self._make_model()
        empty = np.empty((0, 17, 2), dtype=float)
        res = model._estimate_z(empty)
        self.assertEqual(res.shape, (0, 17, 3))

    def test_already_3d_keypoints_returned_unchanged(self):
        model = self._make_model()
        kpts_3d = np.ones((1, 17, 3), dtype=float)
        res = model._estimate_z(kpts_3d)
        np.testing.assert_array_equal(res, kpts_3d)

    def test_root_depth_at_reference_closer_and_farther(self):
        model = self._make_model(focal_length=600.0, ref_depth=2.0)

        # At ref_depth=2.0m -> scale = 600 / 2.0 = 300 px/m -> z_root ~ 0
        pose_ref = _make_coco_pose(17, scale=300.0)
        out_ref = model._estimate_z(pose_ref)
        self.assertEqual(out_ref.shape, (1, 17, 3))
        np.testing.assert_allclose(out_ref[0, 5, 2], 0.0, atol=1.5)

        # Closer (scale=400 px/m) -> z_root < 0 in RDF
        pose_close = _make_coco_pose(17, scale=400.0)
        out_close = model._estimate_z(pose_close)
        self.assertLess(out_close[0, 5, 2], out_ref[0, 5, 2])

        # Farther (scale=200 px/m) -> z_root > 0 in RDF
        pose_far = _make_coco_pose(17, scale=200.0)
        out_far = model._estimate_z(pose_far)
        self.assertGreater(out_far[0, 5, 2], out_ref[0, 5, 2])

    def test_limb_foreshortening_geometry(self):
        scale = 300.0
        model = self._make_model(focal_length=600.0, ref_depth=2.0)
        pose = _make_coco_pose(17, scale=scale)
        scores = np.ones((1, 17), dtype=float)

        out = model._estimate_z(pose, scores=scores)

        # Left arm is fully extended in image plane -> dz == 0
        self.assertAlmostEqual(out[0, 7, 2], out[0, 5, 2], places=5)
        self.assertAlmostEqual(out[0, 9, 2], out[0, 7, 2], places=5)

        # Right forearm has d_2d = 0.10 * scale, L = 0.26 * scale
        expected_dz = -np.sqrt((0.26 * scale) ** 2 - (0.10 * scale) ** 2)
        self.assertAlmostEqual(out[0, 10, 2] - out[0, 8, 2], expected_dz, delta=1.0)

    def test_coco133_propagates_anchor_depths(self):
        model = self._make_model(focal_length=600.0, ref_depth=2.0)
        pose = _make_coco_pose(133, scale=300.0)
        scores = np.ones((1, 133), dtype=float)

        out = model._estimate_z(pose, scores=scores)
        self.assertEqual(out.shape, (1, 133, 3))
        np.testing.assert_allclose(out[0, 17:20, 2], out[0, 15, 2])
        np.testing.assert_allclose(out[0, 20:23, 2], out[0, 16, 2])
        np.testing.assert_allclose(out[0, 23:91, 2], out[0, 0, 2])
        np.testing.assert_allclose(out[0, 91:112, 2], out[0, 9, 2])
        np.testing.assert_allclose(out[0, 112:133, 2], out[0, 10, 2])

    def test_low_confidence_limb_inherits_parent_depth(self):
        model = self._make_model(focal_length=600.0, ref_depth=2.0)
        pose = _make_coco_pose(17, scale=300.0)
        scores = np.ones((1, 17), dtype=float)
        scores[0, 10] = 0.05  # right wrist below threshold

        out = model._estimate_z(pose, scores=scores, thr=0.3)
        self.assertEqual(out[0, 10, 2], out[0, 8, 2])

    def test_filter_and_predict_pass_2d_to_draw_skeleton(self):
        pose = _make_coco_pose(17, scale=300.0)
        scores = np.ones((1, 17), dtype=float)
        mock_backend = MagicMock(return_value=(pose, scores))

        with (
            patch.dict(
                "models.pose_estimator.REGISTRY",
                {"whole_light": lambda d, b: mock_backend},
            ),
            patch("models.pose_estimator.draw_skeleton") as mock_draw,
        ):
            frame = np.zeros((480, 640, 3), dtype=np.uint8)
            mock_draw.return_value = frame
            model = HPE_model(
                mode="whole_light",
                draw=True,
                filter_type="butter",
                filter_enabled=True,
                skeleton_plot=False,
            )
            out_frame, kpts, sc = model.predict(frame)

            self.assertIs(out_frame, frame)
            self.assertEqual(kpts.shape, (1, 17, 3))
            self.assertEqual(len(model._filters), 17)
            self.assertEqual(len(model._filters[0]), 3)
            # draw_skeleton must receive 2D keypoints (..., :2)
            drawn_kpts = mock_draw.call_args.kwargs["keypoints"]
            self.assertEqual(drawn_kpts.shape, (1, 17, 2))
            np.testing.assert_array_equal(sc, scores)

    def test_filter_primed_no_startup_or_reentry_transient(self):
        pose = _make_coco_pose(133, scale=950.0)
        scores = np.ones((1, 133), dtype=float)
        model = self._make_model(
            filter_type="cheb2", filter_enabled=True, skeleton_plot=False
        )

        k3 = model._estimate_z(pose, scores)
        f0 = model._apply_filter(k3, scores)
        f1 = model._apply_filter(k3, scores)
        np.testing.assert_allclose(f0[0, 91:112], k3[0, 91:112], atol=1e-6)
        np.testing.assert_allclose(f1[0, 91:112], k3[0, 91:112], atol=1e-6)

        # Hand disappears then reappears at a new position: must not ramp from 0
        scores_lost = scores.copy()
        scores_lost[0, 91:112] = 0.0
        k3_lost = k3.copy()
        k3_lost[0, 91:112] = 0.0
        model._apply_filter(k3_lost, scores_lost)

        k3_reenter = k3.copy()
        k3_reenter[0, 91:112, 0] += 50.0
        f_reenter = model._apply_filter(k3_reenter, scores)
        np.testing.assert_allclose(
            f_reenter[0, 91:112], k3_reenter[0, 91:112], atol=1e-6
        )

    def test_arm_pose_17_and_133_and_guards(self):
        model = self._make_model()
        k17 = model._estimate_z(_make_coco_pose(17, scale=300.0))[0]
        sc17 = np.ones(17, dtype=float)
        u_u, u_f, R_h = HPE_model._arm_pose(k17, "left", scores=sc17)
        self.assertAlmostEqual(float(np.linalg.norm(u_u)), 1.0, places=6)
        self.assertAlmostEqual(float(np.linalg.norm(u_f)), 1.0, places=6)
        self.assertIsNone(R_h)

        # Low confidence elbow -> rejected
        sc17[7] = 0.1
        self.assertEqual(
            HPE_model._arm_pose(k17, "left", scores=sc17), (None, None, None)
        )

        # 133 keypoints with valid palm -> returns unit vectors + (3, 3) rotation
        k133 = model._estimate_z(_make_coco_pose(133, scale=300.0))[0]
        k133[91 + 5] = [100.0, 200.0, 0.0]
        k133[91 + 17] = [130.0, 200.0, 0.0]
        u_u, u_f, R_h = HPE_model._arm_pose(k133, "left", scores=np.ones(133))
        self.assertIsNotNone(u_u)
        self.assertIsNotNone(u_f)
        self.assertEqual(R_h.shape, (3, 3))


if __name__ == "__main__":
    unittest.main()
