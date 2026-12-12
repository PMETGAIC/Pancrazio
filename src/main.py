import cv2
from acquisition import prova_1
import argparse
import sys

def main(args) -> None:

    if args.RGB:    
        cap = prova_1.open_RGB_camera(args.show_fps)
        if cap is None:
            return
        
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Error: Could not read frame from RGB camera.")
                break

            cv2.imshow('RGB Camera', frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()

def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Orchestrator")
    parser.add_argument('--RGB', type=bool, default=True, help='Enable RGB camera')
    parser.add_argument('--depth', type=bool, default=False, help='Enable depth camera')
    parser.add_argument('--show-fps', action='store_true', help='Show FPS')
    arg = parser.parse_args()
    if arg.RGB == arg.depth:
        print("Error: You must enable either RGB or depth camera, but not both. The default is RGB.")
        arg.RGB = True  # Default to RGB if both are the same
        arg.depth = False
    return arg

if __name__ == "__main__":
    args = parse_arguments()

    main(args)