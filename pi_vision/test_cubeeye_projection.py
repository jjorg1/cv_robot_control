
import time
import cv2
import numpy as np

from camera import Camera
from cubeeye_video_receiver import CubeEyeVideoReceiver


# --------------------------------------------------
# SETTINGS
# --------------------------------------------------

CALIBRATION_FILE = "cubeeye_to_pi_calibration.npz"

HOST = "0.0.0.0"
PORT = 5002

POINT_STEP = 10

# Classification thresholds (meters).
BACKGROUND_THRESHOLD = -0.008
PIECE_HEIGHT_THRESHOLD = 0.015

DEPTH_MIN = 0.05


# --------------------------------------------------
# LOAD CALIBRATION
# --------------------------------------------------

print("Loading CubeEye-to-Pi calibration...")

calibration = np.load(CALIBRATION_FILE)

rvec = calibration["rotation_vector"]
tvec = calibration["translation_vector"]

camera_matrix = calibration["camera_matrix"]
distortion = calibration["distortion"]

# Original CubeEye XYZ measurements of the board.
board_points = calibration["object_points"]

rotation_matrix, _ = cv2.Rodrigues(rvec)

print(
    "Calibration RMS:",
    float(calibration["rms_reprojection_error"]),
    "pixels"
)


# --------------------------------------------------
# FIT CHESSBOARD PLANE
# --------------------------------------------------

board_center = np.mean(board_points, axis=0)

_, _, vh = np.linalg.svd(
    board_points - board_center
)

board_normal = vh[-1]

board_normal /= np.linalg.norm(board_normal)

# Orient the normal toward the CubeEye camera.
# This makes objects closer to the camera have
# positive height above the board.

if np.dot(board_normal, board_center) > 0:
    board_normal *= -1

print("Board center:", board_center)
print("Board normal:", board_normal)


# --------------------------------------------------
# START CAMERAS
# --------------------------------------------------

picam2 = Camera()

cubeeye = CubeEyeVideoReceiver(
    host=HOST,
    port=PORT
)

print("Starting Pi camera...")
picam2.start()

time.sleep(1)

print("Starting CubeEye receiver...")
cubeeye.start()

print("Live projection started. Press Q to quit.")


# --------------------------------------------------
# MAIN LOOP
# --------------------------------------------------

try:

    while True:

        # Get Pi camera image.
        frame_rgb = picam2.capture_frame()

        frame = cv2.cvtColor(
            frame_rgb,
            cv2.COLOR_RGB2BGR
        )

        image_height, image_width = frame.shape[:2]

        # Get latest rotated CubeEye point cloud.
        point_cloud = cubeeye.get_latest_point_cloud()

        if point_cloud is None:

            cv2.imshow("CubeEye projection", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

            continue

        # --------------------------------------------------
        # SUBSAMPLE POINT CLOUD
        # --------------------------------------------------

        sampled = point_cloud[
            ::POINT_STEP,
            ::POINT_STEP
        ]

        points = sampled.reshape(-1, 3)

        # Remove invalid measurements.
        valid = (
            np.isfinite(points).all(axis=1)
            & (points[:, 2] > 0.1)
        )

        points = points[valid]

        # --------------------------------------------------
        # CLASSIFY POINTS BY HEIGHT
        # --------------------------------------------------

        height = (
            points - board_center
        ) @ board_normal

        background = height < BACKGROUND_THRESHOLD

        board = (
            (height >= BACKGROUND_THRESHOLD)
            & (height <= PIECE_HEIGHT_THRESHOLD)
        )

        piece = height > PIECE_HEIGHT_THRESHOLD

        # --------------------------------------------------
        # TRANSFORM CUBEEYE XYZ INTO PI CAMERA COORDINATES
        # --------------------------------------------------

        # points_pi = (
        #     rotation_matrix @ points.T
        #     + tvec.reshape(3, 1)
        # ).T

        # Keep points in front of the Pi camera.
        # valid_depth = (
        #     np.isfinite(points_pi).all(axis=1)
        #     & (points_pi[:, 2] > DEPTH_MIN)
        # )

        # points = points[valid_depth]
        # # points_pi = points_pi[valid_depth]

        # background = background[valid_depth]
        # board = board[valid_depth]
        # piece = piece[valid_depth]

        # --------------------------------------------------
        # PROJECT POINTS INTO PI IMAGE
        # --------------------------------------------------

        projected, _ = cv2.projectPoints(
            points,
            rvec,
            tvec,
            camera_matrix,
            distortion
        )

        projected = projected.reshape(-1, 2)

        u = np.round(projected[:, 0]).astype(int)
        v = np.round(projected[:, 1]).astype(int)

        # Keep points inside the Pi image.
        inside = (
            (u >= 0)
            & (u < image_width)
            & (v >= 0)
            & (v < image_height)
        )

        u = u[inside]
        v = v[inside]

        background = background[inside]
        board = board[inside]
        piece = piece[inside]

        # --------------------------------------------------
        # DRAW PROJECTED POINT CLOUD
        # --------------------------------------------------

        result = frame.copy()

        for x, y, is_background, is_board, is_piece in zip(
            u, v, background, board, piece
        ):

            if is_piece:
                color = (0, 0, 255)       # Red

            elif is_board:
                color = (0, 255, 0)       # Green

            else:
                color = (255, 0, 0)       # Blue

            cv2.circle(
                result,
                (x, y),
                2,
                color,
                -1
            )

        cv2.imshow("CubeEye projection", result)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break


# --------------------------------------------------
# SHUTDOWN
# --------------------------------------------------

finally:

    print("Stopping cameras...")

    cubeeye.stop()
    picam2.stop()

    cv2.destroyAllWindows()

    print("Stopped.")
