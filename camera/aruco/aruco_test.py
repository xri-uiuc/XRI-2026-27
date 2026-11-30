"""
ArUco marker detection + distance estimation using solvePnP.

Requirements:  pip install opencv-contrib-python numpy   (OpenCV >= 4.7)
Usage:         python aruco_distance.py --size 0.05 --dict DICT_4X4_50
               (--size is the REAL side length of the printed black square, in meters)
Optional:      --calib calib.npz   (file containing 'camera_matrix' and 'dist_coeffs')
"""
import argparse
import cv2
import numpy as np


def get_camera_params(calib_path, frame_shape):
    if calib_path:
        data = np.load(calib_path)
        return data["camera_matrix"], data["dist_coeffs"]
    # Fallback: rough guess (focal length ~ image width). Distances will be approximate!
    h, w = frame_shape[:2]
    f = w
    K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]], dtype=np.float64)
    return K, np.zeros((5, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=float, required=True, help="marker side length in meters")
    ap.add_argument("--dict", default="DICT_4X4_50", help="ArUco dictionary name")
    ap.add_argument("--calib", default=None, help=".npz with camera_matrix, dist_coeffs")
    ap.add_argument("--cam", type=int, default=0)
    args = ap.parse_args()

    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, args.dict))
    detector = cv2.aruco.ArucoDetector(dictionary, cv2.aruco.DetectorParameters())

    # 3D corners of the marker in its own frame (centered at origin, Z=0)
    # Order must match ArUco output: TL, TR, BR, BL
    s = args.size / 2
    obj_pts = np.array([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]], dtype=np.float32)

    cap = cv2.VideoCapture(args.cam)
    K = dist = None

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if K is None:
            K, dist = get_camera_params(args.calib, frame.shape)

        corners, ids, _ = detector.detectMarkers(frame)

        if ids is not None:
            cv2.aruco.drawDetectedMarkers(frame, corners, ids)
            for c, marker_id in zip(corners, ids.flatten()):
                img_pts = c.reshape(4, 2).astype(np.float32)
                ok, rvec, tvec = cv2.solvePnP(
                    obj_pts, img_pts, K, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE
                )
                if not ok:
                    continue

                distance = float(np.linalg.norm(tvec))  # camera -> marker center
                cv2.drawFrameAxes(frame, K, dist, rvec, tvec, args.size * 0.5)

                x, y = img_pts[0].astype(int)
                cv2.putText(frame, f"ID {marker_id}: {distance:.2f} m", (x, y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        cv2.imshow("ArUco distance", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()