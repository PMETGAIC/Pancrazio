from pathlib import Path
import tempfile

import mujoco
import numpy as np

_XML_DIR = Path(r"src\external\openarmx_mujoco").resolve()
_OLD_ROOT = "/home/openarmx/VLA_new/src/openarmx_mujoco"
R_C2R = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])
_Q_REST = {
    "left": np.array([0.0, -0.35, 0.15, 1.5, 0.0, 0.45, 0.0]),
    "right": np.array([0.0, 0.35, -0.15, 1.5, 0.0, -0.45, 0.0]),
}
_W_POST = np.array([1.0, 1.0, 1.0, 5.0, 1.0, 1.0, 1.0])
DEFAULTS = dict(
    scale=0.2, alpha=0.25, max_reach=0.62, min_z=0.05, max_y=-0.05,
    tcp_z=0.155, lam=0.1, w_pos=8.0, w_rot=0.5, k_post=0.1, k_lim=10.0,
    lim_margin=0.15, n_iter=20, max_step=0.25, max_frame_step=0.25,
)


def load_model(scene: str = "openarmx_control_scene.xml") -> mujoco.MjModel:
    xmls = list(_XML_DIR.glob("*.xml"))
    with tempfile.TemporaryDirectory() as tmp:
        for f in xmls:
            txt = f.read_text(encoding="utf-8")
            for other in xmls:
                txt = txt.replace(f"{_OLD_ROOT}/{other.name}", other.name)
            (Path(tmp) / f.name).write_text(
                txt.replace(_OLD_ROOT, _XML_DIR.as_posix()), encoding="utf-8"
            )
        return mujoco.MjModel.from_xml_path(str(Path(tmp) / scene))


def rot_err(target_R: np.ndarray, cur_R: np.ndarray) -> np.ndarray:
    q, w = np.empty(4), np.empty(3)
    mujoco.mju_mat2Quat(
        q, np.ascontiguousarray(target_R @ cur_R.T, dtype=np.float64).ravel()
    )
    mujoco.mju_quat2Vel(w, -q if q[0] < 0 else q, 1.0)
    return w


class OpenArmSim:
    def __init__(self, scene: str = "openarmx_control_scene.xml", **cfg):
        if unknown := set(cfg) - DEFAULTS.keys():
            raise TypeError(f"Parametri non validi: {sorted(unknown)}")
        self.cfg = {**DEFAULTS, **cfg}
        self.m = load_model(scene)
        self.d, self._ik_d = mujoco.MjData(self.m), mujoco.MjData(self.m)
        self._jacp, self._jacr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
        self._state: dict[str, dict[str, np.ndarray]] = {}
        self._q_ik: dict[str, np.ndarray] = {}
        self.targets: dict[str, tuple[np.ndarray, np.ndarray | None]] = {}
        self._tcp = np.array([0.0, 0.0, self.cfg["tcp_z"]], dtype=np.float64)

        c = self.cfg
        self.arms: dict[str, dict] = {}
        for side in ("left", "right"):
            jnts = [self.m.joint(f"openarmx_{side}_joint{i}").id for i in range(1, 8)]
            q_min, q_max = self.m.jnt_range[jnts].T.copy()
            margin = np.minimum(c["lim_margin"], 0.25 * (q_max - q_min))
            w_post = _W_POST * c["k_post"]
            q_rest = np.clip(_Q_REST[side], q_min, q_max)
            qpos = self.m.jnt_qposadr[jnts]
            act = [self.m.actuator(f"openarmx_{side}_joint{i}_pos").id for i in range(1, 8)]
            bid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, f"{side}_gripper_center_viz")
            self.arms[side] = dict(
                ee_id=self.m.body(f"openarmx_{side}_link7").id,
                shoulder_id=self.m.body(f"openarmx_{side}_link1").id,
                act=act, qpos=qpos, dof=self.m.jnt_dofadr[jnts],
                q_min=q_min, q_max=q_max, lo=q_min + margin, hi=q_max - margin,
                q_rest=q_rest, w_post=w_post, reg=c["lam"] ** 2 + w_post,
                mocap=int(self.m.body_mocapid[bid]) if bid >= 0 else -1,
            )
            self.d.qpos[qpos] = self.d.ctrl[act] = q_rest

        mujoco.mj_forward(self.m, self.d)
        for side, a in self.arms.items():
            if a["mocap"] >= 0:
                self.d.mocap_pos[a["mocap"]] = self.ee_pos(side)

    def ee_pos(self, arm: str, data: mujoco.MjData | None = None) -> np.ndarray:
        d = self.d if data is None else data
        ee = self.arms[arm]["ee_id"]
        return d.xpos[ee] + d.xmat[ee].reshape(3, 3) @ self._tcp

    def _clamp(self, arm: str, pos: np.ndarray) -> np.ndarray:
        c, p = self.cfg, pos.copy()
        p[1], p[2] = min(p[1], c["max_y"]), max(p[2], c["min_z"])
        sh = self.d.xpos[self.arms[arm]["shoulder_id"]]
        rel = p - sh
        dist = float(np.linalg.norm(rel))
        if dist > c["max_reach"] > 0.0:
            p = sh + rel * (c["max_reach"] / dist)
            p[1], p[2] = min(p[1], c["max_y"]), max(p[2], c["min_z"])
        return p

    def remap(
        self, arm: str, pos: np.ndarray, rot: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray | None]:
        c = self.cfg
        p = np.asarray(pos, dtype=np.float64).ravel()
        R = np.eye(3) if rot is None else np.asarray(rot, dtype=np.float64).reshape(3, 3)
        q, Rf = np.empty(4), np.empty(9)
        mujoco.mju_mat2Quat(q, np.ascontiguousarray(R).ravel())
        if arm not in self._state:
            ee = self.arms[arm]["ee_id"]
            self._state[arm] = dict(
                c0=p.copy(), R0=R.copy(), f=p.copy(), qf=q.copy(),
                p0=self.ee_pos(arm), Re0=self.d.xmat[ee].reshape(3, 3).copy(),
            )
        s = self._state[arm]
        a = c["alpha"]
        s["f"] = a * p + (1.0 - a) * s["f"]
        s["qf"] = a * (-q if np.dot(q, s["qf"]) < 0 else q) + (1.0 - a) * s["qf"]
        s["qf"] /= np.linalg.norm(s["qf"])
        mujoco.mju_quat2Mat(Rf, s["qf"])
        p_rob = self._clamp(arm, s["p0"] + R_C2R @ ((s["f"] - s["c0"]) * c["scale"]))
        R_rob = (R_C2R @ Rf.reshape(3, 3) @ s["R0"].T @ R_C2R.T) @ s["Re0"]
        return p_rob, (R_rob if rot is not None else None)

    def ik(
        self, arm: str, pos: np.ndarray, rot: np.ndarray | None = None, use_remap: bool = True
    ) -> np.ndarray:
        pos, rot = (
            self.remap(arm, pos, rot)
            if use_remap
            else (self._clamp(arm, np.asarray(pos, dtype=np.float64).ravel()), rot)
        )
        a, c = self.arms[arm], self.cfg
        self.targets[arm] = (pos, rot)
        if a["mocap"] >= 0:
            self.d.mocap_pos[a["mocap"]] = pos

        use_rot = rot is not None and c["w_rot"] > 0.0
        ik_d = self._ik_d
        ik_d.qpos[:] = self.d.qpos
        q_prev = self._q_ik.get(arm, self.d.qpos[a["qpos"]]).copy()
        q = q_prev.copy()

        for _ in range(c["n_iter"]):
            ik_d.qpos[a["qpos"]] = q
            mujoco.mj_kinematics(self.m, ik_d)
            mujoco.mj_comPos(self.m, ik_d)
            cur_pos = self.ee_pos(arm, ik_d)
            mujoco.mj_jac(self.m, ik_d, self._jacp, self._jacr if use_rot else None, cur_pos, a["ee_id"])
            J = c["w_pos"] * self._jacp[:, a["dof"]]
            err = c["w_pos"] * (pos - cur_pos)
            if use_rot:
                J = np.vstack([J, c["w_rot"] * self._jacr[:, a["dof"]]])
                err = np.concatenate([err, c["w_rot"] * rot_err(rot, ik_d.xmat[a["ee_id"]].reshape(3, 3))])
            viol = np.maximum(0.0, a["lo"] - q) - np.maximum(0.0, q - a["hi"])
            w_lim = np.where(viol != 0.0, c["k_lim"], 0.0)
            dq = np.linalg.solve(
                J.T @ J + np.diag(a["reg"] + w_lim),
                J.T @ err + a["w_post"] * (a["q_rest"] - q) + w_lim * viol,
            )
            q_new = np.clip(q + np.clip(dq, -c["max_step"], c["max_step"]), a["q_min"], a["q_max"])
            if np.linalg.norm(q_new - q) < 1e-4:
                q = q_new
                break
            q = q_new

        if c["max_frame_step"] > 0.0:
            q = np.clip(
                q_prev + np.clip(q - q_prev, -c["max_frame_step"], c["max_frame_step"]),
                a["q_min"], a["q_max"],
            )
        self._q_ik[arm] = q.copy()
        return q

    def step(self, q_l: np.ndarray | None = None, q_r: np.ndarray | None = None, dt: float | None = None) -> None:
        for side, cmd in (("left", q_l), ("right", q_r)):
            if cmd is not None:
                a = self.arms[side]
                self.d.ctrl[a["act"]] = np.clip(cmd, a["q_min"], a["q_max"])
        n = 15 if dt is None else max(1, min(int(round(dt / self.m.opt.timestep)), 50))
        for _ in range(n):
            mujoco.mj_step(self.m, self.d)
