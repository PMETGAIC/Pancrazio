import time
from collections import deque

import cv2

from models.pose_estimator import HPE_model

timestamps = deque(maxlen=30)


def open_RGB_camera(
    cam_h: int, cam_w: int, show_fps: bool = False, max_fps: int = 30
) -> cv2.VideoCapture | None:
    print("Inizializzazione camera RGB...")
    cap = cv2.VideoCapture(0)  # di solito la webcam sta sullo 0
    if not cap.isOpened():
        print("Error: Impossibile aprire la camera.")
        return None
    else:
        print("Camera RGB trovata.")
        print(f"Massimi fps settati - {max_fps} -")
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, cam_w)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cam_h)
        cap.set(cv2.CAP_PROP_FPS, max_fps)
        print(
            f"Reali: {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))} @ {cap.get(cv2.CAP_PROP_FPS)} FPS"
        )

    return cap


def draw_meta(frame, text):
    h, w = frame.shape[:2]
    font, scale, thick = cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1
    (tw, th), _ = cv2.getTextSize(text, font, scale, thick)
    y1, y2, x1, x2 = max(0, h - th - 16), h - 6, 8, min(w, tw + 16)
    frame[y1:y2, x1:x2] = (frame[y1:y2, x1:x2] * 0.5).astype("uint8")
    cv2.putText(
        frame, text, (12, h - 10), font, scale, (220, 220, 220), thick, cv2.LINE_AA
    )


def step(cap: cv2.VideoCapture, hpe: HPE_model) -> None:
    ret, frame = cap.read()
    if not ret:
        print("Error: Impossibile leggere dalla camera.")
        return

    timestamps.append(time.perf_counter())
    fps = (
        (len(timestamps) - 1) / max(timestamps[-1] - timestamps[0], 1e-6)
        if len(timestamps) > 1
        else 0.0
    )

    h, w = frame.shape[:2]
    draw_meta(frame, f"{w}x{h} | {fps:.1f} FPS")

    if hpe is None:
        print("Error: Impossibile caricare il modello.")
    else:
        frame, _keypoints, _scores = hpe.predict(frame=frame)

    cv2.imshow("RGB Camera", frame)
