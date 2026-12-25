from pathlib import Path
import tempfile
import time
import numpy as np
import mujoco
import mujoco.viewer


def load_model(scene: str = "openarmx_control_scene.xml") -> mujoco.MjModel:
    base = Path(r"src\external\openarmx_mujoco").resolve()
    old = "/home/openarmx/VLA_new/src/openarmx_mujoco"
    xmls = list(base.glob("*.xml"))
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        for f in xmls:
            txt = f.read_text(encoding="utf-8")
            for other in xmls:
                txt = txt.replace(f"{old}/{other.name}", other.name)
            (tmp_dir / f.name).write_text(
                txt.replace(old, base.as_posix()), encoding="utf-8"
            )
        return mujoco.MjModel.from_xml_path(str(tmp_dir / scene))


_Q_REST = {
    "left": np.array([0.0, -0.35, 0.15, 1.5, 0.0, 0.45, 0.0], dtype=np.float64),
    "right": np.array([0.0, 0.35, -0.15, 1.5, 0.0, -0.45, 0.0], dtype=np.float64),
}


class OpenArmSim:
    def __init__(
        self,
        scene: str = "openarmx_control_scene.xml",
        target_type: str = "ee",
        scale: float = 0.2,
        alpha: float = 0.35,
        R_c2r: np.ndarray | None = None,
        max_reach: float = 0.48, #0.44 #0.38
        min_z: float = 0.05,
        max_y: float = -0.05,
        lam: float = 0.1,
        w_pos: float = 8.0,
        w_rot: float = 2.0,
        k_post: float = 0.3,
        k_lim: float = 10.0,
        lim_margin: float = 0.15,
        n_iter: int = 20,
        max_step: float = 0.25,
    ):
        self.m = load_model(scene)
        self.d = mujoco.MjData(self.m)
        self._ik_d = mujoco.MjData(self.m)
        self.target_type = target_type
        self.scale = scale
        self.alpha = alpha
        self.max_reach = float(max_reach)
        self.min_z = float(min_z)
        self.max_y = float(max_y)
        self.lam = float(lam)
        self.w_pos = float(w_pos)
        self.w_rot = float(w_rot)
        self.k_post = float(k_post)
        self.k_lim = float(k_lim)
        self.lim_margin = float(lim_margin)
        self.n_iter = int(n_iter)
        self.max_step = float(max_step)
        self._jacp = np.zeros((3, self.m.nv))
        self._jacr = np.zeros((3, self.m.nv))
        self._q_err = np.zeros(4)
        self._rot_err_buf = np.zeros(3)
        # Camera RDF (+X right, +Y down, +Z away) -> Robot (+X left, -Y front, +Z up)
        self.R_c2r = (
            np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], dtype=np.float64)
            if R_c2r is None
            else np.asarray(R_c2r, dtype=np.float64)
        )

        ees = [
            i
            for i in range(self.m.nbody)
            if any(k in self.m.body(i).name.lower() for k in ("link7", "hand"))
        ]
        self.ee_l_id = next(
            i
            for i in ees
            if "left" in self.m.body(i).name.lower()
            or "l_" in self.m.body(i).name.lower()
        )
        self.ee_r_id = next(i for i in ees if i != self.ee_l_id)

        self.arms = {
            "left": self._build_arm(self.ee_l_id, _Q_REST["left"]),
            "right": self._build_arm(self.ee_r_id, _Q_REST["right"]),
        }
        self._mocap_ids = {}
        for side, name in (
            ("left", "left_gripper_center_viz"),
            ("right", "right_gripper_center_viz"),
        ):
            bid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, name)
            if bid >= 0 and self.m.body_mocapid[bid] >= 0:
                self._mocap_ids[side] = int(self.m.body_mocapid[bid])

        for side, a in self.arms.items():
            q0 = np.clip(a["q_rest"], a["q_min"], a["q_max"])
            self.d.qpos[a["qpos_ids"]] = q0
            self.d.ctrl[a["act_ids"]] = q0
        mujoco.mj_forward(self.m, self.d)

        for side, mid in self._mocap_ids.items():
            self.d.mocap_pos[mid] = self.d.xpos[self.arms[side]["ee_id"]]

        self._remap_state: dict[str, dict[str, np.ndarray]] = {}
        self._q_ik: dict[str, np.ndarray] = {}

    def _build_arm(self, ee_id: int, q_rest: np.ndarray) -> dict:
        chain, b = [], ee_id
        while b > 0:
            adr, num = int(self.m.body_jntadr[b]), int(self.m.body_jntnum[b])
            chain.extend(range(adr, adr + num))
            b = int(self.m.body_parentid[b])
        j2a = {int(self.m.actuator_trnid[a, 0]): a for a in range(self.m.nu)}
        jnts = [j for j in chain if j in j2a][:7][::-1]
        lim = self.m.jnt_limited[jnts].astype(bool)
        q_min = np.where(lim, self.m.jnt_range[jnts, 0], -np.inf)
        q_max = np.where(lim, self.m.jnt_range[jnts, 1], np.inf)
        w_post = np.array([1.0, 1.0, 1.0, 5.0, 1.0, 1.0, 1.0])[: len(jnts)] * self.k_post
        margin = np.minimum(self.lim_margin, 0.25 * (q_max - q_min))

        return {
            "ee_id": ee_id,
            "shoulder_id": int(self.m.jnt_bodyid[jnts[0]]),
            "act_ids": [j2a[j] for j in jnts],
            "qpos_ids": [self.m.jnt_qposadr[j] for j in jnts],
            "q_min": q_min,
            "q_max": q_max,
            "lo": q_min + margin,
            "hi": q_max - margin,
            "dof_ids": [self.m.jnt_dofadr[j] for j in jnts],
            "q_rest": np.clip(q_rest[: len(jnts)], q_min, q_max),
            "w_post": w_post,
            "reg": self.lam**2 + w_post,
        }

    def _clamp_target(self, arm: str, pos: np.ndarray) -> np.ndarray:
        p = pos.copy()
        p[1] = min(p[1], self.max_y)
        p[2] = max(p[2], self.min_z)
        shoulder = self.d.xpos[self.arms[arm]["shoulder_id"]]
        rel = p - shoulder
        dist = float(np.linalg.norm(rel))
        if dist > self.max_reach > 0.0:
            p = shoulder + rel * (self.max_reach / dist)
            p[1] = min(p[1], self.max_y)
            p[2] = max(p[2], self.min_z)
        return p

    @staticmethod
    def _ortho(R: np.ndarray) -> np.ndarray:
        U, _, Vt = np.linalg.svd(R)
        if np.linalg.det(U @ Vt) < 0:
            U[:, -1] *= -1
        return U @ Vt

    def remap(
        self, arm: str, pos: np.ndarray, rot: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray | None]:
        p = np.asarray(pos, dtype=np.float64).ravel()
        R_in = np.eye(3) if rot is None else rot
        R = self._ortho(np.asarray(R_in, dtype=np.float64).reshape(3, 3))
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, np.ascontiguousarray(R).ravel())
        if arm not in self._remap_state:
            ee_id = self.arms[arm]["ee_id"]
            self._remap_state[arm] = {
                "c0": p.copy(),
                "R0": R.copy(),
                "f": p.copy(),
                "qf": q.copy(),
                "p0": self.d.xpos[ee_id].copy(),
                "Re0": self.d.xmat[ee_id].reshape(3, 3).copy(),
            }
        s = self._remap_state[arm]
        s["f"] = self.alpha * p + (1.0 - self.alpha) * s["f"]
        if np.dot(q, s["qf"]) < 0:
            q = -q
        s["qf"] = self.alpha * q + (1.0 - self.alpha) * s["qf"]
        s["qf"] /= np.linalg.norm(s["qf"])
        Rf = np.zeros(9)
        mujoco.mju_quat2Mat(Rf, s["qf"])
        M = self.R_c2r
        p_rob = self._clamp_target(arm, s["p0"] + M @ ((s["f"] - s["c0"]) * self.scale))
        R_rob = (M @ Rf.reshape(3, 3) @ s["R0"].T @ M.T) @ s["Re0"]
        return p_rob, (R_rob if rot is not None else None)

    def reset_remap(self) -> None:
        self._remap_state.clear()
        self._q_ik.clear()

    def dq(self, arm: str) -> np.ndarray:
        return self.d.qvel[self.arms[arm]["dof_ids"]].copy()

    def jac_p(self, arm: str) -> np.ndarray:
        jacp = np.zeros((3, self.m.nv))
        mujoco.mj_jacBody(self.m, self.d, jacp, None, self.arms[arm]["ee_id"])
        return jacp[:, self.arms[arm]["dof_ids"]]

    @property
    def ee_l_pos(self) -> np.ndarray:
        return self.d.xpos[self.ee_l_id].copy()

    @property
    def ee_r_pos(self) -> np.ndarray:
        return self.d.xpos[self.ee_r_id].copy()

    def q(self, arm: str) -> np.ndarray:
        return self.d.qpos[self.arms[arm]["qpos_ids"]].copy()

    def _rot_err(self, target_R: np.ndarray, cur_R: np.ndarray) -> np.ndarray:
        mujoco.mju_mat2Quat(
            self._q_err,
            np.ascontiguousarray(target_R @ cur_R.T, dtype=np.float64).ravel(),
        )
        if self._q_err[0] < 0:
            self._q_err *= -1
        mujoco.mju_quat2Vel(self._rot_err_buf, self._q_err, 1.0)
        return self._rot_err_buf

    def ik(
        self,
        arm: str,
        pos: np.ndarray,
        rot: np.ndarray | None = None,
        use_remap: bool = True,
    ) -> np.ndarray:
        if use_remap:
            pos, rot = self.remap(arm, pos, rot)
        else:
            pos = self._clamp_target(arm, np.asarray(pos, dtype=np.float64).ravel())
        if arm in self._mocap_ids:
            self.d.mocap_pos[self._mocap_ids[arm]] = pos

        a = self.arms[arm]
        qpos_ids, dof_ids = a["qpos_ids"], a["dof_ids"]
        use_rot = rot is not None and self.w_rot > 0.0
        ik_d = self._ik_d
        ik_d.qpos[:] = self.d.qpos
        q = self._q_ik.get(arm, self.d.qpos[qpos_ids]).copy()

        for _ in range(self.n_iter):
            ik_d.qpos[qpos_ids] = q
            mujoco.mj_kinematics(self.m, ik_d)
            mujoco.mj_comPos(self.m, ik_d)
            mujoco.mj_jacBody(
                self.m, ik_d, self._jacp, self._jacr if use_rot else None, a["ee_id"]
            )

            J = self.w_pos * self._jacp[:, dof_ids]
            err = self.w_pos * (pos - ik_d.xpos[a["ee_id"]])
            if use_rot:
                J = np.vstack([J, self.w_rot * self._jacr[:, dof_ids]])
                cur_R = ik_d.xmat[a["ee_id"]].reshape(3, 3)
                err = np.concatenate([err, self.w_rot * self._rot_err(rot, cur_R)])

            viol = np.maximum(0.0, a["lo"] - q) - np.maximum(0.0, q - a["hi"])
            w_lim = np.where(viol != 0.0, self.k_lim, 0.0)
            dq = np.linalg.solve(
                J.T @ J + np.diag(a["reg"] + w_lim),
                J.T @ err + a["w_post"] * (a["q_rest"] - q) + w_lim * viol,
            )
            q_new = np.clip(
                q + np.clip(dq, -self.max_step, self.max_step), a["q_min"], a["q_max"]
            )
            if np.linalg.norm(q_new - q) < 1e-4:
                q = q_new
                break
            q = q_new

        self._q_ik[arm] = q.copy()
        return q

    def step(
        self,
        q_l: np.ndarray | None = None,
        q_r: np.ndarray | None = None,
        dt: float | None = None,
        n_steps: int | None = None,
    ) -> None:
        for name, cmd in (("left", q_l), ("right", q_r)):
            if cmd is not None:
                a = self.arms[name]
                self.d.ctrl[a["act_ids"]] = np.clip(cmd, a["q_min"], a["q_max"])
        if n_steps is None:
            if dt is not None:
                n_steps = max(1, min(int(round(dt / self.m.opt.timestep)), 50))
            else:
                n_steps = 15
        for _ in range(n_steps):
            mujoco.mj_step(self.m, self.d)
