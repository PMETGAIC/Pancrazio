import argparse
from pathlib import Path

import cv2

from acquisition import cam
from acquisition.recorder import Recorder
from models.pose_estimator import HPE_model

DEFAULT_REC_DIR = Path(__file__).resolve().parent.parent / "recording/"


def main(args) -> None:
    # ciclo della camera RGB
    if not args.RGB:
        return

    cap = cam.open_RGB_camera(args.cam_h, args.cam_w, args.show_fps, args.max_fps)
    if cap is None:
        return

    # definizione del modello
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

    rec.start()
    while True:
        cam.step(cap, hpe, rec)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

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
    parser.add_argument("--skeleton_plot", default=True, help="enable skeleton filter")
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
