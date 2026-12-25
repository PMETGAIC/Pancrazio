import argparse
from pathlib import Path
import numpy as np

import cv2

from acquisition import cam
from acquisition.recorder import Recorder
from models.pose_estimator import HPE_model
from models.pose_mujoco import OpenArmSim
from contextlib import nullcontext
import time 
import mujoco

DEFAULT_REC_DIR = Path(__file__).resolve().parent.parent / "recording/"


def main(args) -> None:
    if not args.RGB:
        return

    cap = cam.open_RGB_camera(args.cam_h, args.cam_w, args.show_fps, args.max_fps)
    if cap is None:
        return

    hpe = HPE_model(
        args.HPE_mode,
        device=args.device,
        backend="onnxruntime",
        draw=args.show_skel,
        filter_type=args.filter_type,
        filter_enabled=args.filter_enabled,
        skeleton_plot=args.skeleton_plot,
    )

    rec = Recorder(
        filepath=DEFAULT_REC_DIR,
        mode=args.rec_mode,
        channels=args.rec_ch or ["x", "y"],
        fps=args.rec_fps,
        codec=args.rec_codec,
        buffer_size=args.rec_buf,
        enabled=args.rec,
        metadata=vars(args),
    )

    sim = OpenArmSim(target_type=args.target_type) if args.System == "mujoco" else None
    viewer_ctx = (
        mujoco.viewer.launch_passive(
            sim.m, sim.d, show_left_ui=False, show_right_ui=False
        )
        if sim is not None
        else nullcontext()
    )

    rec.start()
    try:
        with viewer_ctx as v:
            t_prev = time.perf_counter()
            while v is None or v.is_running():
                kpts, scores = cam.step(cap, hpe, rec)
                t_now = time.perf_counter()
                dt = t_now - t_prev
                t_prev = t_now
                if sim is not None:
                    q_l, q_r = None, None
                    if kpts is not None and len(kpts) > 0:
                        sc0 = scores[0] if scores is not None and len(scores) > 0 else None
                        c_l, R_l = hpe._hand_pose(kpts[0], "left", scores=sc0)
                        c_r, R_r = hpe._hand_pose(kpts[0], "right", scores=sc0)
                        if c_l is not None:
                            q_l = sim.ik("left", c_l, R_l)
                        if c_r is not None:
                            q_r = sim.ik("right", c_r, R_r)
                    
                    sim.step(q_l, q_r, dt=dt)
                    v.sync(state_only=True)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        if hasattr(rec, "stop"):
            rec.stop()
        cap.release()
        cv2.destroyAllWindows()


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Orchestrator")
    # parametri della camera
    parser.add_argument("--RGB", type=bool, default=True, help="Enable RGB camera")
    parser.add_argument("--depth", type=bool, default=False, help="Enable depth camera")
    parser.add_argument("--max_fps", type=int, default=30, help="set max fps")
    parser.add_argument("--show_fps", action="store_true", help="Show FPS")
    parser.add_argument("--cam_h", type=int, default=640, help="window heigth")
    parser.add_argument("--cam_w", type=int, default=480, help="window width")
    # parametri del modello
    parser.add_argument(
        "--HPE_mode",
        type=str,
        default="whole_light",
        choices={"whole_light", "whole_bal", "whole_perf", "whole_track", "body_bal"},
    )
    parser.add_argument(
        "--device", type=str, default="cuda", help="Set the device for the inference"
    )
    parser.add_argument(
        "--show_skel", type=bool, default=True, help="show the skeleton online"
    )
    parser.add_argument(
        "--filter_type",
        type=str,
        default="cheb2",
        choices={"cheb1", "cheb2", "butter"},
        help="show the skeleton online",
    )
    parser.add_argument("--filter_enabled", default=True, help="enable the filter")
    parser.add_argument("--skeleton_plot", default=False, help="enable skeleton filter")
    # parametri del recorder
    parser.add_argument("--rec", action="store_true", help="enable recording")
    parser.add_argument(
        "--f_path", type=str, default="./recording", help="output directory"
    )
    parser.add_argument(
        "--rec_mode",
        type=str,
        default="csv",
        choices=["csv", "video", "both"],
        help="recording mode",
    )
    parser.add_argument("--rec_fps", type=float, default=15.0, help="video fps")
    parser.add_argument(
        "--rec_codec", type=str, default="mp4v", help="video fourcc codec"
    )
    parser.add_argument(
        "--rec_buf", type=int, default=150, help="csv flush buffer size"
    )
    parser.add_argument("--rec_ch", nargs="+", default=None, help="csv channel names")
    # parametri del target
    parser.add_argument("--System", type=str, default="mujoco", choices={"mujoco", "ros2", "none"})
    parser.add_argument("--target_type", type=str, default="ee", choices= {"ee","pose"} ,help="choice between ee and pose emulation")

    arg = parser.parse_args()
    if arg.RGB == arg.depth:
        print(
            "Error: You must enable either RGB or depth camera, but not both. The default is RGB."
        )
        arg.RGB = True  # Default to RGB if both are the same
        arg.depth = False
    return arg


if __name__ == "__main__":
    args = parse_arguments()

    main(args)
