"""
Webcam frame recorder.

Controls (click the video window first so it has focus):
    1-5   : start recording; frames are saved continuously into that folder
    SPACE : stop recording
    q/ESC : quit

Install:  pip install opencv-python
Run:      python webcam_capture.py
"""

import os
import time
import cv2

# ---- Configuration ---------------------------------------------------------
CAMERA_INDEX = 0                       # try 1, 2... if you have several cameras
BASE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataset")
                                       # ^ "dataset" folder next to this script (not the cwd)
FOLDER_NAMES = {                       # rename these to your class labels
    ord("1"): "gesture_1",
    ord("2"): "gesture_2",
    ord("3"): "gesture_3",
    ord("4"): "gesture_4",
    ord("5"): "gesture_5",
}
IMAGE_EXT = ".jpg"
SAVE_INTERVAL = 0.1                    # seconds between saved frames (0.1 = ~10 fps)
                                       # set to 0 to save every single frame
# ----------------------------------------------------------------------------


def main():
    # Create the folders and count any images already in them
    counts = {}
    for key, name in FOLDER_NAMES.items():
        path = os.path.join(BASE_DIR, name)
        os.makedirs(path, exist_ok=True)
        counts[key] = len([f for f in os.listdir(path) if f.lower().endswith(IMAGE_EXT)])

    print(f"Saving images under: {os.path.abspath(BASE_DIR)}")

    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera at index {CAMERA_INDEX}")

    recording_key = None               # which folder we're recording into (None = idle)
    last_save = 0.0
    seq = 0                            # tie-breaker so filenames are always unique

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Failed to read frame from camera.")
            break

        now = time.time()

        # Save the raw frame if we're recording and enough time has passed
        if recording_key is not None and now - last_save >= SAVE_INTERVAL:
            name = FOLDER_NAMES[recording_key]
            filename = f"{int(now * 1000)}_{seq}{IMAGE_EXT}"
            cv2.imwrite(os.path.join(BASE_DIR, name, filename), frame)
            counts[recording_key] += 1
            seq += 1
            last_save = now

        # Draw the HUD on a copy so saved images stay clean
        display = frame.copy()
        for i, (key, name) in enumerate(FOLDER_NAMES.items()):
            active = key == recording_key
            color = (0, 0, 255) if active else (0, 255, 0)
            text = f"[{chr(key)}] {name}: {counts[key]}"
            cv2.putText(display, text, (10, 25 + i * 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        if recording_key is not None:
            cv2.circle(display, (display.shape[1] - 30, 30), 10, (0, 0, 255), -1)
            cv2.putText(display, f"REC -> {FOLDER_NAMES[recording_key]}  (SPACE to stop)",
                        (10, display.shape[0] - 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        else:
            cv2.putText(display, "Idle - press 1-5 to record",
                        (10, display.shape[0] - 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)

        cv2.imshow("Webcam (1-5 record, SPACE stop, q quit)", display)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):      # q or ESC
            break
        elif key == ord(" "):
            if recording_key is not None:
                print(f"Stopped recording into {FOLDER_NAMES[recording_key]} "
                      f"(total: {counts[recording_key]})")
            recording_key = None
        elif key in FOLDER_NAMES:
            recording_key = key
            last_save = 0.0            # save the first frame immediately
            print(f"Recording into {FOLDER_NAMES[key]}...")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()