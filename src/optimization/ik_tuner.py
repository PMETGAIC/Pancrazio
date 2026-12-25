import argparse
import csv
import itertools
import sys
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import mujoco.viewer
import numpy as np

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from models.pose_estimator import HPE_model
from models.pose_mujoco import OpenArmSim, rot_err


def _resolve_csv(path: str | Path) -> Path:
    p = Path(path)
    if not p.exists():
        candidate = SRC_DIR.parent / p
        if candidate.exists():
            p = candidate
    return p / f"{p.name}.csv" if p.is_dir() else p


def load_hand_trajectory(
    run_path: str | Path,
    filter_type: str = "cheb2",
    filter_enabled: bool = True,
    target_type: str = "ee",
    mirror: bool = False,
) -> tuple[list[dict], dict[str, int]]:
    csv_path = _resolve_csv(run_path)
    with csv_path.open("r", newline="") as f:
        rows = [r for r in csv.reader(f)][1:]
    if not rows:
        raise ValueError(f"Nessun frame trovato in {csv_path}")

    with patch.dict(
        "models.pose_estimator.REGISTRY", {"whole_light": lambda d, b: MagicMock()}
    ):
        hpe = HPE_model(
            "whole_light", filter_type=filter_type, filter_enabled=filter_enabled
        )

    frames: list[dict] = []
    prev_t: float | None = None
    prev_R: dict[str, np.ndarray | None] = {"left": None, "right": None}
    flips = {"left": 0, "right": 0}

    for r in rows:
        if not r:
            continue
        t = float(r[0])
        dt = float(np.clip(t - prev_t, 1e-3, 0.2)) if prev_t is not None else 1.0 / 15.0
        prev_t = t

        vals = [float(x) for x in r[1:] if x != ""]
        if len(vals) >= 532:
            kpts3d = np.array(vals[:399], dtype=float).reshape(1, 133, 3)
            scores = np.array(vals[399:532], dtype=float).reshape(1, 133)
        elif len(vals) >= 399:
            kpts2d = np.array(vals[:266], dtype=float).reshape(1, 133, 2)
            scores = np.array(vals[266:399], dtype=float).reshape(1, 133)
            kpts3d = hpe._estimate_z_torso_relative(kpts2d, scores)
            if filter_enabled:
                kpts3d = hpe._apply_filter(kpts3d, scores)
        else:
            continue

        arms_data: dict[str, tuple] = {}
        for arm in ("left", "right"):
            src = ("right" if arm == "left" else "left") if mirror else arm
            if target_type == "pose":
                u_u, u_f, R = hpe._arm_pose(kpts3d[0], src, scores=scores[0])
                arms_data[arm] = (u_u, u_f, R)
            else:
                c, R = hpe._hand_pose(kpts3d[0], src, scores=scores[0])
                arms_data[arm] = (c, R)
            if R is not None and prev_R[arm] is not None:
                tr = float(np.trace(R @ prev_R[arm].T))
                ang = np.rad2deg(np.arccos(np.clip((tr - 1.0) * 0.5, -1.0, 1.0)))
                if ang > 90.0:
                    flips[arm] += 1
            if R is not None:
                prev_R[arm] = R

        frames.append(
            {"dt": dt, "left": arms_data["left"], "right": arms_data["right"]}
        )

    return frames, flips


def _solve_frame(sim: OpenArmSim, fr: dict, target_type: str, mirror: bool):
    cmds: dict[str, np.ndarray | None] = {"left": None, "right": None}
    for arm in ("left", "right"):
        if target_type == "pose":
            u_u, u_f, R = fr[arm]
            if u_u is not None:
                cmds[arm] = sim.ik_pose(arm, u_u, u_f, rot=R, mirror=mirror)
        else:
            c, R = fr[arm]
            if c is not None:
                cmds[arm] = sim.ik(arm, c, R, mirror=mirror)
    return cmds["left"], cmds["right"]


def evaluate(
    frames: list[dict], target_type: str = "ee", mirror: bool = False, **sim_kwargs
) -> dict:
    sim = OpenArmSim(**sim_kwargs)
    pos_errs, rot_errs, dq_max_list = [], [], []
    prev_q: dict[str, np.ndarray | None] = {"left": None, "right": None}

    for fr in frames:
        ql, qr = _solve_frame(sim, fr, target_type, mirror)
        targets: dict[str, tuple[np.ndarray, np.ndarray | None]] = {}
        for arm, q in (("left", ql), ("right", qr)):
            if q is None:
                continue
            if prev_q[arm] is not None:
                dq_max_list.append(float(np.max(np.abs(q - prev_q[arm]))))
            prev_q[arm] = q
            targets[arm] = sim.targets[arm]

        sim.step(ql, qr, dt=fr["dt"])
        for arm, (p_t, R_t) in targets.items():
            ee_id = sim.arms[arm]["ee_id"]
            cur_p = sim.d.xpos[ee_id] if target_type == "pose" else sim.ee_pos(arm)
            pos_errs.append(float(np.linalg.norm(p_t - cur_p)))
            if R_t is not None:
                cur_R = sim.d.xmat[ee_id].reshape(3, 3)
                rot_errs.append(float(np.linalg.norm(rot_err(R_t, cur_R))))

    pos_mean = float(np.mean(pos_errs)) if pos_errs else np.nan
    pos_max = float(np.max(pos_errs)) if pos_errs else np.nan
    rot_mean = float(np.mean(rot_errs)) if rot_errs else np.nan
    rot_max = float(np.max(rot_errs)) if rot_errs else np.nan
    dq_p95 = float(np.percentile(dq_max_list, 95)) if dq_max_list else np.nan
    dq_max = float(np.max(dq_max_list)) if dq_max_list else np.nan
    score = pos_mean + 0.12 * rot_mean + 0.08 * dq_p95 + 0.05 * max(0.0, dq_max - 0.25)
    return {
        "pos_mean": pos_mean,
        "pos_max": pos_max,
        "rot_mean": rot_mean,
        "rot_max": rot_max,
        "dq_p95": dq_p95,
        "dq_max": dq_max,
        "score": score,
    }


def sweep(
    frames: list[dict],
    top_k: int = 8,
    target_type: str = "ee",
    mirror: bool = False,
) -> list[tuple[dict, dict]]:
    grid = {
        "w_rot": [0.5, 1.0, 2.0],
        "lam": [0.05, 0.1],
        "k_post": [0.1, 0.3],
        "alpha": [0.25, 0.35],
    }
    keys = list(grid.keys())
    results = []
    for combo in itertools.product(*grid.values()):
        cfg = dict(zip(keys, combo))
        metrics = evaluate(frames, target_type=target_type, mirror=mirror, **cfg)
        results.append((cfg, metrics))
    results.sort(key=lambda item: item[1]["score"])
    print(
        f"{'rank':>4} | {'w_rot':>5} {'lam':>5} {'k_post':>6} {'alpha':>5} | "
        f"{'pos_m':>7} {'pos_max':>7} {'rot_m':>7} {'dq_p95':>7} {'dq_max':>7} | {'score':>7}"
    )
    print("-" * 88)
    for idx, (cfg, m) in enumerate(results[:top_k], 1):
        print(
            f"{idx:4d} | {cfg['w_rot']:5.2f} {cfg['lam']:5.2f} {cfg['k_post']:6.2f} {cfg['alpha']:5.2f} | "
            f"{m['pos_mean']:7.4f} {m['pos_max']:7.4f} {m['rot_mean']:7.4f} {m['dq_p95']:7.4f} {m['dq_max']:7.4f} | {m['score']:7.4f}"
        )
    return results


def replay(
    frames: list[dict], target_type: str = "ee", mirror: bool = False, **sim_kwargs
) -> None:
    sim = OpenArmSim(**sim_kwargs)
    with mujoco.viewer.launch_passive(
        sim.m, sim.d, show_left_ui=False, show_right_ui=False
    ) as v:
        for fr in frames:
            if not v.is_running():
                break
            t0 = time.perf_counter()
            ql, qr = _solve_frame(sim, fr, target_type, mirror)
            sim.step(ql, qr, dt=fr["dt"])
            v.sync(state_only=True)
            sleep_s = fr["dt"] - (time.perf_counter() - t0)
            if sleep_s > 0:
                time.sleep(sleep_s)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Valutazione, tuning automatico e replay offline dell'IK su registrazioni."
    )
    parser.add_argument("run", nargs="?", default="recording/run_0001")
    parser.add_argument(
        "--eval", action="store_true", help="Valuta i parametri correnti"
    )
    parser.add_argument("--sweep", action="store_true", help="Grid search automatico")
    parser.add_argument(
        "--replay", action="store_true", help="Replay nel viewer MuJoCo"
    )
    parser.add_argument("--target_type", choices=["ee", "pose"], default="ee")
    parser.add_argument("--mirror", action="store_true")
    parser.add_argument("--w_rot", type=float, default=None)
    parser.add_argument("--lam", type=float, default=None)
    parser.add_argument("--k_post", type=float, default=None)
    parser.add_argument("--alpha", type=float, default=None)
    parser.add_argument("--scale", type=float, default=None)
    args = parser.parse_args()

    frames, flips = load_hand_trajectory(
        args.run, target_type=args.target_type, mirror=args.mirror
    )
    print(f"Caricati {len(frames)} frame da {args.run} | R flips >90deg: {flips}")

    overrides = {
        k: v
        for k, v in (
            ("w_rot", args.w_rot),
            ("lam", args.lam),
            ("k_post", args.k_post),
            ("alpha", args.alpha),
            ("scale", args.scale),
        )
        if v is not None
    }

    if args.sweep:
        sweep(frames, target_type=args.target_type, mirror=args.mirror)
    elif args.replay:
        replay(frames, target_type=args.target_type, mirror=args.mirror, **overrides)
    else:
        m = evaluate(
            frames, target_type=args.target_type, mirror=args.mirror, **overrides
        )
        print(
            f"pos_mean={m['pos_mean']:.4f}m pos_max={m['pos_max']:.4f}m | "
            f"rot_mean={m['rot_mean']:.4f}rad rot_max={m['rot_max']:.4f}rad | "
            f"dq_p95={m['dq_p95']:.4f} dq_max={m['dq_max']:.4f} rad/frame | score={m['score']:.4f}"
        )


if __name__ == "__main__":
    main()
