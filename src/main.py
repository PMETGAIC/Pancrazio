import cv2
from acquisition.cam import open_RGB_camera, draw_meta, step
from models.pose_estimator import HPE_model
import argparse
import sys


def main(args) -> None:

    # ciclo della camera RGB
    if args.RGB:
        cap = open_RGB_camera(args.cam_h, args.cam_w, args.show_fps, args.max_fps)
        if cap is None:
            return

    # definizione del modello
    hpe = HPE_model(
        args.HPE_mode,
        device=args.device,
        backend="onnxruntime",
        draw=args.show_skel,
        filter_type=args.filter_type,
    )

    while True:
        step(cap, hpe)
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
        default="cheb1",
        choices={"cheb1, cheb2, butt"},
        help="show the skeleton online",
    )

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
