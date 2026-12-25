import tempfile
from pathlib import Path

import mujoco
import numpy as np

_XML_DIR = Path(__file__).resolve().parents[1] / "external" / "openarmx_mujoco"
_OLD_ROOT = "/home/openarmx/VLA_new/src/openarmx_mujoco"
R_C2R = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])
_M_X = np.diag([-1.0, 1.0, 1.0])
_Q_REST = {
    "left": np.array([0.0, -0.35, 0.15, 1.5, 0.0, 0.45, 0.0]),
    "right": np.array([0.0, 0.35, -0.15, 1.5, 0.0, -0.45, 0.0]),
}
_W_POST = np.array([1.0, 1.0, 1.0, 5.0, 1.0, 1.0, 1.0])
DEFAULTS = {
    "scale": 0.2,
    "alpha": 0.25,
    "max_reach": 0.62,
    "min_z": 0.05,
    "max_y": -0.05,
    "tcp_z": 0.155,
    "lam": 0.1,
    "w_pos": 8.0,
    "w_rot": 1.5,
    "w_elbow": 6.0,
    "k_post": 0.1,
    "pose_alpha": 0.35,
    "pose_k_post": 0.05,
    "pose_max_y": 0.15,
    "k_lim": 10.0,
    "lim_margin": 0.08,
    "n_iter": 20,
    "max_step": 0.25,
    "max_frame_step": 0.25,
}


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


def _smooth_rot(
    rot: np.ndarray, q_prev: np.ndarray | None, alpha: float
) -> tuple[np.ndarray, np.ndarray]:
    q, Rf = np.empty(4), np.empty(9)
    mujoco.mju_mat2Quat(
        q, np.ascontiguousarray(rot, dtype=np.float64).reshape(3, 3).ravel()
    )
    if q_prev is None:
        qf = q.copy()
    else:
        qf = alpha * (-q if np.dot(q, q_prev) < 0 else q) + (1.0 - alpha) * q_prev
        qf /= np.linalg.norm(qf)
    mujoco.mju_quat2Mat(Rf, qf)
    return qf, Rf.reshape(3, 3)


class OpenArmSim:
    def __init__(self, scene: str = "openarmx_control_scene.xml", **cfg):
        if unknown := set(cfg) - DEFAULTS.keys():
            raise TypeError(f"Parametri non validi: {sorted(unknown)}")
        self.cfg = {**DEFAULTS, **cfg}
        self.m = load_model(scene)
        self.d, self._ik_d = mujoco.MjData(self.m), mujoco.MjData(self.m)
        self._jacp = np.zeros((3, self.m.nv))
        self._jacp_el = np.zeros((3, self.m.nv))
        self._jacr = np.zeros((3, self.m.nv))
        self._state: dict[str, dict[str, np.ndarray]] = {}
        self._pose_state: dict[str, dict[str, np.ndarray | None]] = {}
        self._q_ik: dict[str, np.ndarray] = {}
        self.targets: dict[str, tuple[np.ndarray, np.ndarray | None]] = {}
        self.elbow_targets: dict[str, np.ndarray] = {}
        self._tcp = np.array([0.0, 0.0, self.cfg["tcp_z"]], dtype=np.float64)

        mujoco.mj_forward(self.m, self._ik_d)
        c = self.cfg
        self.arms: dict[str, dict] = {}
        for side in ("left", "right"):
            jnts = [self.m.joint(f"openarmx_{side}_joint{i}").id for i in range(1, 8)]
            q_min, q_max = self.m.jnt_range[jnts].T.copy()
            margin = np.minimum(c["lim_margin"], 0.25 * (q_max - q_min))
            w_post = _W_POST * c["k_post"]
            w_post_pose = np.full(7, c["pose_k_post"])
            q_rest = np.clip(_Q_REST[side], q_min, q_max)
            qpos = self.m.jnt_qposadr[jnts]
            act = [
                self.m.actuator(f"openarmx_{side}_joint{i}_pos").id for i in range(1, 8)
            ]
            bid = mujoco.mj_name2id(
                self.m, mujoco.mjtObj.mjOBJ_BODY, f"{side}_gripper_center_viz"
            )
            ee_id = self.m.body(f"openarmx_{side}_link7").id
            elbow_id = self.m.body(f"openarmx_{side}_link4").id
            sh0 = self._ik_d.xpos[self.m.body(f"openarmx_{side}_link2").id].copy()
            el0 = self._ik_d.xpos[elbow_id]
            self.arms[side] = {
                "ee_id": ee_id,
                "elbow_id": elbow_id,
                "shoulder_id": self.m.body(f"openarmx_{side}_link1").id,
                "sh0": sh0,
                "L_upper": float(np.linalg.norm(el0 - sh0)),
                "L_forearm": float(np.linalg.norm(self._ik_d.xpos[ee_id] - el0)),
                "act": act,
                "qpos": qpos,
                "dof": self.m.jnt_dofadr[jnts],
                "q_min": q_min,
                "q_max": q_max,
                "lo": q_min + margin,
                "hi": q_max - margin,
                "q_rest": q_rest,
                "w_post": w_post,
                "reg": c["lam"] ** 2 + w_post,
                "w_post_pose": w_post_pose,
                "reg_pose": c["lam"] ** 2 + w_post_pose,
                "mocap": int(self.m.body_mocapid[bid]) if bid >= 0 else -1,
            }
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
        self,
        arm: str,
        pos: np.ndarray,
        rot: np.ndarray | None = None,
        mirror: bool = False,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        c = self.cfg
        p = np.asarray(pos, dtype=np.float64).ravel().copy()
        R = (
            np.eye(3)
            if rot is None
            else np.asarray(rot, dtype=np.float64).reshape(3, 3)
        )
        if mirror:
            p[0] = -p[0]
            R = _M_X @ R @ _M_X
        if arm not in self._state:
            qf, Rf = _smooth_rot(R, None, c["alpha"])
            self._state[arm] = {
                "c0": p.copy(),
                "f": p.copy(),
                "qf": qf,
                "p0": self.ee_pos(arm),
            }
        else:
            s = self._state[arm]
            s["f"] = c["alpha"] * p + (1.0 - c["alpha"]) * s["f"]
            s["qf"], Rf = _smooth_rot(R, s["qf"], c["alpha"])
        s = self._state[arm]
        p_rob = self._clamp(arm, s["p0"] + R_C2R @ ((s["f"] - s["c0"]) * c["scale"]))
        return p_rob, (R_C2R @ Rf if rot is not None else None)

    def remap_arm(
        self,
        arm: str,
        u_upper: np.ndarray,
        u_forearm: np.ndarray,
        rot: np.ndarray | None = None,
        mirror: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        c, a = self.cfg, self.arms[arm]
        u_u = np.asarray(u_upper, dtype=np.float64).ravel()
        u_f = np.asarray(u_forearm, dtype=np.float64).ravel()
        u_u, u_f = u_u / np.linalg.norm(u_u), u_f / np.linalg.norm(u_f)
        R = None if rot is None else np.asarray(rot, dtype=np.float64).reshape(3, 3)
        if mirror:
            u_u, u_f = _M_X @ u_u, _M_X @ u_f
            if R is not None:
                R = _M_X @ R @ _M_X
        d_u, d_f = R_C2R @ u_u, R_C2R @ u_f

        alpha = c["pose_alpha"]
        if arm not in self._pose_state:
            self._pose_state[arm] = {"du": d_u.copy(), "df": d_f.copy(), "qf": None}
        s = self._pose_state[arm]
        for k, d in (("du", d_u), ("df", d_f)):
            blended = alpha * d + (1.0 - alpha) * s[k]
            n = float(np.linalg.norm(blended))
            s[k] = blended / n if n > 1e-6 else d.copy()

        R_rob = None
        if R is not None:
            s["qf"], Rf = _smooth_rot(R_C2R @ R, s["qf"], alpha)
            R_rob = Rf

        p_el = a["sh0"] + a["L_upper"] * s["du"]
        p_wr = p_el + a["L_forearm"] * s["df"]
        for p in (p_el, p_wr):
            p[1], p[2] = min(p[1], c["pose_max_y"]), max(p[2], c["min_z"])
        return p_el, p_wr, R_rob

    def _solve_dls(
        self, arm: str, task_fn, w_post: np.ndarray, reg: np.ndarray
    ) -> np.ndarray:
        a, c = self.arms[arm], self.cfg
        ik_d = self._ik_d
        ik_d.qpos[:] = self.d.qpos
        q_prev = self._q_ik.get(arm, self.d.qpos[a["qpos"]]).copy()
        q = q_prev.copy()

        for _ in range(c["n_iter"]):
            ik_d.qpos[a["qpos"]] = q
            mujoco.mj_kinematics(self.m, ik_d)
            mujoco.mj_comPos(self.m, ik_d)
            J, err = task_fn(ik_d, a)
            viol = np.maximum(0.0, a["lo"] - q) - np.maximum(0.0, q - a["hi"])
            w_lim = np.where(viol != 0.0, c["k_lim"], 0.0)
            dq = np.linalg.solve(
                J.T @ J + np.diag(reg + w_lim),
                J.T @ err + w_post * (a["q_rest"] - q) + w_lim * viol,
            )
            q_new = np.clip(
                q + np.clip(dq, -c["max_step"], c["max_step"]), a["q_min"], a["q_max"]
            )
            if np.linalg.norm(q_new - q) < 1e-4:
                q = q_new
                break
            q = q_new

        if c["max_frame_step"] > 0.0:
            q = np.clip(
                q_prev + np.clip(q - q_prev, -c["max_frame_step"], c["max_frame_step"]),
                a["q_min"],
                a["q_max"],
            )
        self._q_ik[arm] = q.copy()
        return q

    def ik(
        self,
        arm: str,
        pos: np.ndarray,
        rot: np.ndarray | None = None,
        use_remap: bool = True,
        mirror: bool = False,
    ) -> np.ndarray:
        pos, rot = (
            self.remap(arm, pos, rot, mirror=mirror)
            if use_remap
            else (self._clamp(arm, np.asarray(pos, dtype=np.float64).ravel()), rot)
        )
        a, c = self.arms[arm], self.cfg
        self.targets[arm] = (pos, rot)
        if a["mocap"] >= 0:
            self.d.mocap_pos[a["mocap"]] = pos
        use_rot = rot is not None and c["w_rot"] > 0.0

        def _task(ik_d, arm_cfg):
            cur_pos = self.ee_pos(arm, ik_d)
            mujoco.mj_jac(
                self.m,
                ik_d,
                self._jacp,
                self._jacr if use_rot else None,
                cur_pos,
                arm_cfg["ee_id"],
            )
            J = c["w_pos"] * self._jacp[:, arm_cfg["dof"]]
            err = c["w_pos"] * (pos - cur_pos)
            if use_rot:
                J = np.vstack([J, c["w_rot"] * self._jacr[:, arm_cfg["dof"]]])
                err = np.concatenate(
                    [
                        err,
                        c["w_rot"]
                        * rot_err(rot, ik_d.xmat[arm_cfg["ee_id"]].reshape(3, 3)),
                    ]
                )
            return J, err

        return self._solve_dls(arm, _task, a["w_post"], a["reg"])

    def ik_pose(
        self,
        arm: str,
        u_upper: np.ndarray,
        u_forearm: np.ndarray,
        rot: np.ndarray | None = None,
        mirror: bool = False,
    ) -> np.ndarray:
        p_el, p_wr, R_rob = self.remap_arm(
            arm, u_upper, u_forearm, rot=rot, mirror=mirror
        )
        a, c = self.arms[arm], self.cfg
        self.elbow_targets[arm] = p_el
        self.targets[arm] = (p_wr, R_rob)
        if a["mocap"] >= 0:
            self.d.mocap_pos[a["mocap"]] = p_wr
        use_rot = R_rob is not None and c["w_rot"] > 0.0

        def _task(ik_d, arm_cfg):
            cur_el = ik_d.xpos[arm_cfg["elbow_id"]]
            cur_wr = ik_d.xpos[arm_cfg["ee_id"]]
            mujoco.mj_jac(
                self.m, ik_d, self._jacp_el, None, cur_el, arm_cfg["elbow_id"]
            )
            mujoco.mj_jac(
                self.m,
                ik_d,
                self._jacp,
                self._jacr if use_rot else None,
                cur_wr,
                arm_cfg["ee_id"],
            )
            dof = arm_cfg["dof"]
            rows_J = [
                c["w_pos"] * self._jacp[:, dof],
                c["w_elbow"] * self._jacp_el[:, dof],
            ]
            rows_e = [c["w_pos"] * (p_wr - cur_wr), c["w_elbow"] * (p_el - cur_el)]
            if use_rot:
                rows_J.append(c["w_rot"] * self._jacr[:, dof])
                rows_e.append(
                    c["w_rot"]
                    * rot_err(R_rob, ik_d.xmat[arm_cfg["ee_id"]].reshape(3, 3))
                )
            return np.vstack(rows_J), np.concatenate(rows_e)

        return self._solve_dls(arm, _task, a["w_post_pose"], a["reg_pose"])

    def step(
        self,
        q_l: np.ndarray | None = None,
        q_r: np.ndarray | None = None,
        dt: float | None = None,
    ) -> None:
        for side, cmd in (("left", q_l), ("right", q_r)):
            if cmd is not None:
                a = self.arms[side]
                self.d.ctrl[a["act"]] = np.clip(cmd, a["q_min"], a["q_max"])
        n = 15 if dt is None else max(1, min(round(dt / self.m.opt.timestep), 50))
        for _ in range(n):
            mujoco.mj_step(self.m, self.d)
