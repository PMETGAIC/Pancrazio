import cv2

def open_RGB_camera(show_fps: bool = False) -> cv2.VideoCapture | None:
    # Open the RGB camera (usually camera index 0)
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open RGB camera.")
        return None
    if show_fps:
        cap.set(cv2.CAP_PROP_FPS, 30)
    return cap