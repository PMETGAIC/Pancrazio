import unittest

import mujoco
import numpy as np

from models.pose_estimator import HPE_model
from models.pose_mujoco import OpenArmSim, rot_err


def _make_hand_kpts(cx=320.0, cy=240.0, cz=0.0, dx=0.0, dy=0.0, dz=0.0):
    kpts = np.zeros((133, 3), dtype=float)
    lx, ly, lz = cx - 100.0 + dx, cy + dy, cz + dz
    kpts[91:112] = [lx, ly, lz]
    kpts[91 + 0] = [lx, ly + 40.0, lz]
    kpts[91 + 5] = [lx - 15.0, ly, lz]
    kpts[91 + 9] = [lx, ly - 10.0, lz]
    kpts[91 + 17] = [lx + 15.0, ly, lz]

    rx, ry, rz = cx + 100.0 - dx, cy + dy, cz + dz
    kpts[112:133] = [rx, ry, rz]
    kpts[112 + 0] = [rx, ry + 40.0, rz]
    kpts[112 + 5] = [rx + 15.0, ry, rz]
    kpts[112 + 9] = [rx, ry - 10.0, rz]
    kpts[112 + 17] = [rx - 15.0, ry, rz]
    return kpts


class TestOpenArmSim(unittest.TestCase):
    def test_initial_pose_is_non_singular(self):
        sim = OpenArmSim()
        for arm in ("left", "right"):
            a = sim.arms[arm]
            jacp = np.zeros((3, sim.m.nv))
            jacr = np.zeros((3, sim.m.nv))
            mujoco.mj_jac(sim.m, sim.d, jacp, jacr, sim.ee_pos(arm), a["ee_id"])
            J = np.vstack([jacp[:, a["dof"]], jacr[:, a["dof"]]])
            min_sv = float(np.min(np.linalg.svd(J, compute_uv=False)))
            self.assertGreater(min_sv, 0.05)

    def test_remap_axes_direction(self):
        sim = OpenArmSim(scale=1.0, alpha=1.0)
        p0, _ = sim.remap("left", np.array([0.0, 0.0, 0.0]), np.eye(3))
        # Cam -Y (hand up) -> Robot +Z (up)
        p_up, _ = sim.remap("left", np.array([0.0, -0.1, 0.0]), np.eye(3))
        self.assertGreater(p_up[2], p0[2] + 0.05)
        # Cam -Z (hand forward towards cam) -> Robot -Y (forward)
        p_fwd, _ = sim.remap("left", np.array([0.0, 0.0, -0.1]), np.eye(3))
        self.assertLess(p_fwd[1], p0[1] - 0.05)

    def test_reaches_interior_target_both_arms(self):
        sim = OpenArmSim()
        kpts0 = _make_hand_kpts()
        c_l0, R_l0 = HPE_model._hand_pose(kpts0, "left")
        c_r0, R_r0 = HPE_model._hand_pose(kpts0, "right")
        sim.ik("left", c_l0, R_l0)
        sim.ik("right", c_r0, R_r0)

        # Interior reachable shift: 50px X, -60px Y (up), -40px Z (forward)
        kpts1 = _make_hand_kpts(dx=50.0, dy=-60.0, dz=-40.0)
        c_l, R_l = HPE_model._hand_pose(kpts1, "left")
        c_r, R_r = HPE_model._hand_pose(kpts1, "right")

        for _ in range(30):
            q_l = sim.ik("left", c_l, R_l)
            q_r = sim.ik("right", c_r, R_r)
            sim.step(q_l, q_r, dt=1.0 / 30.0)

        for arm in ("left", "right"):
            target, _ = sim.targets[arm]
            err = float(np.linalg.norm(target - sim.ee_pos(arm)))
            self.assertLess(err, 0.02, f"{arm} arm failed to reach target: err={err:.4f}m")

    def test_hand_pose_guards_low_scores(self):
        kpts = _make_hand_kpts()
        low_scores = np.zeros(133, dtype=float)
        c, R = HPE_model._hand_pose(kpts, "left", scores=low_scores)
        self.assertIsNone(c)
        self.assertIsNone(R)

        high_scores = np.ones(133, dtype=float)
        c, R = HPE_model._hand_pose(kpts, "left", scores=high_scores)
        self.assertIsNotNone(c)
        self.assertEqual(c.shape, (3,))
        self.assertEqual(R.shape, (3, 3))

    def test_remap_clamps_unreachable_target(self):
        sim = OpenArmSim(scale=1.0, alpha=1.0)
        sim.remap("left", np.array([0.0, 0.0, 0.0]), np.eye(3))
        p_far, _ = sim.remap("left", np.array([5.0, 5.0, -10.0]), np.eye(3))
        shoulder = sim.d.xpos[sim.arms["left"]["shoulder_id"]]
        self.assertLessEqual(
            float(np.linalg.norm(p_far - shoulder)), sim.cfg["max_reach"] + 1e-6
        )
        self.assertGreaterEqual(p_far[2], sim.cfg["min_z"] - 1e-6)
        p_back, _ = sim.remap("left", np.array([0.0, 0.0, 5.0]), np.eye(3))
        self.assertLessEqual(p_back[1], sim.cfg["max_y"] + 1e-6)

    def test_ik_tracks_wrist_rotation(self):
        sim = OpenArmSim(alpha=1.0)
        p0 = np.zeros(3)
        sim.ik("left", p0, np.eye(3))

        # 30 deg rotation around camera Z (in-plane wrist roll)
        ang = np.deg2rad(30.0)
        R_z = np.array(
            [[np.cos(ang), -np.sin(ang), 0.0], [np.sin(ang), np.cos(ang), 0.0], [0.0, 0.0, 1.0]]
        )
        for _ in range(30):
            q_l = sim.ik("left", p0, R_z)
            sim.step(q_l, None, dt=1.0 / 30.0)

        _, R_target = sim.targets["left"]
        cur_R = sim.d.xmat[sim.arms["left"]["ee_id"]].reshape(3, 3)
        err = float(np.linalg.norm(rot_err(R_target, cur_R)))
        self.assertLess(err, 0.15, f"wrist rotation did not converge: err={err:.4f} rad")

        # rot=None works cleanly for position-only IK
        q_pos_only = sim.ik("left", p0, rot=None)
        self.assertEqual(q_pos_only.shape, (7,))

    def test_ee_pos_is_centered_between_fingers(self):
        sim = OpenArmSim()
        for side in ("left", "right"):
            ee_id = sim.arms[side]["ee_id"]
            R7 = sim.d.xmat[ee_id].reshape(3, 3)
            local_tcp = R7.T @ (sim.ee_pos(side) - sim.d.xpos[ee_id])
            np.testing.assert_allclose(local_tcp, [0.0, 0.0, sim.cfg["tcp_z"]], atol=1e-6)
            lf = sim.d.xpos[sim.m.body(f"openarmx_{side}_left_finger").id]
            rf = sim.d.xpos[sim.m.body(f"openarmx_{side}_right_finger").id]
            # Equidistant from both fingers
            self.assertAlmostEqual(
                float(np.linalg.norm(sim.ee_pos(side) - lf)),
                float(np.linalg.norm(sim.ee_pos(side) - rf)),
                places=5,
            )


if __name__ == "__main__":
    unittest.main()
