from pathlib import Path
import tempfile
import time
import numpy as np
import mujoco
import mujoco.viewer

_COLORS = {
    "left": np.array([0.2, 0.6, 1.0, 0.7], dtype=np.float32),
    "right": np.array([1.0, 0.2, 0.2, 0.7], dtype=np.float32),
}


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


class OpenArmSim:
    def __init__(
        self,
        scene: str = "openarmx_control_scene.xml",
        target_type: str = "ee",
        scale: float = 0.1,
        alpha: float = 0.2,
        R_c2r: np.ndarray | None = None,
    ):
        self.m = load_model(scene)
        self.d = mujoco.MjData(self.m)
        self.target_type = target_type
        self.scale = scale
        self.alpha = alpha
        self.R_c2r = (
            np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=np.float64)
            if R_c2r is None
            else np.asarray(R_c2r, dtype=np.float64)
        )
        mujoco.mj_forward(self.m, self.d)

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
            "left": self._build_arm(self.ee_l_id),
            "right": self._build_arm(self.ee_r_id),
        }
        self._targets: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._remap_state: dict[str, dict[str, np.ndarray]] = {}

    def _build_arm(self, ee_id: int) -> dict:
        chain, b = [], ee_id
        while b > 0:
            adr, num = int(self.m.body_jntadr[b]), int(self.m.body_jntnum[b])
            chain.extend(range(adr, adr + num))
            b = int(self.m.body_parentid[b])
        j2a = {int(self.m.actuator_trnid[a, 0]): a for a in range(self.m.nu)}
        jnts = [j for j in chain if j in j2a][:7][::-1]
        lim = self.m.jnt_limited[jnts].astype(bool)

        return {
            "ee_id": ee_id,
            "act_ids": [j2a[j] for j in jnts],
            "qpos_ids": [self.m.jnt_qposadr[j] for j in jnts],
            "q_min": np.where(lim, self.m.jnt_range[jnts, 0], -np.inf),
            "q_max": np.where(lim, self.m.jnt_range[jnts, 1], np.inf),
            "dof_ids": [self.m.jnt_dofadr[j] for j in jnts],
        }

    def remap(
        self, arm: str, pos: np.ndarray, rot: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        p = np.asarray(pos, dtype=np.float64).ravel()
        R = np.asarray(rot, dtype=np.float64).reshape(3, 3)
        if arm not in self._remap_state:
            ee_id = self.arms[arm]["ee_id"]
            self._remap_state[arm] = {
                "c0": p.copy(),
                "R0": R.copy(),
                "f": p.copy(),
                "p0": self.d.xpos[ee_id].copy(),
                "Re0": self.d.xmat[ee_id].reshape(3, 3).copy(),
            }
        s = self._remap_state[arm]
        s["f"] = self.alpha * p + (1.0 - self.alpha) * s["f"]
        M = np.diag([-1.0, -1.0, 1.0]) @ self.R_c2r
        p_rob = s["p0"] + M @ ((s["f"] - s["c0"]) * self.scale)
        R_rob = (M @ R @ s["R0"].T @ M.T) @ s["Re0"]
        return p_rob, R_rob
    def reset_remap(self) -> None:
        self._remap_state.clear()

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

    def ik(
        self,
        arm: str,
        pos: np.ndarray,
        rot: np.ndarray,
        v=None,
        lam: float = 0.08,
        gain_p: float = 0.3,
        gain_r: float = 0.2,
        use_remap: bool = True,
    ) -> np.ndarray:
        if use_remap:
            pos, rot = self.remap(arm, pos, rot)
        if v is not None:
            self._targets[arm] = (pos, rot)
            self.draw_targets(v, list(self._targets.values()))
        a = self.arms[arm]
        jacp, jacr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
        mujoco.mj_jacBody(self.m, self.d, jacp, jacr, a["ee_id"])
        J = np.vstack([jacp[:, a["dof_ids"]], jacr[:, a["dof_ids"]]])
        cur_p = self.d.xpos[a["ee_id"]]
        cur_R = self.d.xmat[a["ee_id"]].reshape(3, 3)
        q_err, rot_err = np.zeros(4), np.zeros(3)
        mujoco.mju_mat2Quat(
            q_err, np.ascontiguousarray(rot @ cur_R.T, dtype=np.float64).ravel()
        )
        if q_err[0] < 0:
            q_err = -q_err
        mujoco.mju_quat2Vel(rot_err, q_err, 1.0)
        err = np.concatenate([gain_p * (pos - cur_p), gain_r * rot_err])
        dq = J.T @ np.linalg.solve(J @ J.T + (lam**2) * np.eye(6), err)
        return np.clip(self.q(arm) + dq, a["q_min"], a["q_max"])

    @staticmethod
    def draw_targets(v, targets: list[tuple[np.ndarray, np.ndarray]]) -> None:
        v.user_scn.ngeom = len(targets)
        size = np.array([0.04, 0.025, 0.008])
        colors = tuple(_COLORS.values())
        for i, (pos, rot) in enumerate(targets):
            mujoco.mjv_initGeom(
                v.user_scn.geoms[i],
                mujoco.mjtGeom.mjGEOM_BOX,
                size,
                np.asarray(pos, dtype=np.float64),
                np.asarray(rot, dtype=np.float64).ravel(),
                colors[i % len(colors)],
            )

    def step(
        self, q_l: np.ndarray | None = None, q_r: np.ndarray | None = None
    ) -> None:
        for name, cmd in (("left", q_l), ("right", q_r)):
            if cmd is not None:
                a = self.arms[name]
                self.d.ctrl[a["act_ids"]] = np.clip(cmd, a["q_min"], a["q_max"])
        mujoco.mj_step(self.m, self.d)