import cv2
from acquisition.cam import open_RGB_camera, draw_meta, step
import argparse
import sys


def main(args) -> None:

    if args.RGB:
        cap = open_RGB_camera(args.cam_h, args.cam_w, args.show_fps, args.max_fps)
        if cap is None:
            return

        while True:
            step(cap)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        cap.release()
        cv2.destroyAllWindows()


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Orchestrator")
    parser.add_argument("--RGB", type=bool, default=True, help="Enable RGB camera")
    parser.add_argument("--depth", type=bool, default=False, help="Enable depth camera")
    parser.add_argument("--max_fps", type=int, default=30, help="set max fps")
    parser.add_argument("--show_fps", action="store_true", help="Show FPS")
    parser.add_argument("--cam_h", type=int, default=640, help="window heigth")
    parser.add_argument("--cam_w", type=int, default=480, help="window width")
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
