"""
Run the trained YOLOv8 classifier on the live webcam feed and overlay the prediction.

Controls (click the video window first so it has focus):
    q/ESC : quit

Run:  python test.py
"""

from pathlib import Path

import cv2
from ultralytics import YOLO

# ---- Configuration ---------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
WEIGHTS = SCRIPT_DIR / "runs" / "classify" / "gesture_cls" / "weights" / "best.pt"
CAMERA_INDEX = 0                       # try 1, 2... if you have several cameras
IMGSZ = 224                            # should match the size used in train.py
# ----------------------------------------------------------------------------


def main():
    if not WEIGHTS.is_file():
        raise FileNotFoundError(f"Weights not found: {WEIGHTS}\nRun train.py first.")

    model = YOLO(str(WEIGHTS))

    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera at index {CAMERA_INDEX}")

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Failed to read frame from camera.")
            break

        # Run the classifier on the current frame
        result = model.predict(frame, imgsz=IMGSZ, verbose=False)[0]
        probs = result.probs
        label = result.names[probs.top1]
        conf = float(probs.top1conf)

        # Overlay the top prediction, plus the top 3 for context
        cv2.putText(display := frame.copy(), f"{label}  {conf:.0%}", (10, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
        for i, idx in enumerate(probs.top5[:3]):
            line = f"{result.names[idx]}: {float(probs.data[idx]):.0%}"
            cv2.putText(display, line, (10, 65 + i * 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)

        cv2.imshow("Gesture classifier (q to quit)", display)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):      # q or ESC
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()