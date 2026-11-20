
import time
import cv2
import numpy as np

from pathlib import Path
from picamera2 import Picamera2
from cubeeye_video_receiver import CubeEyeVideoReceiver


# --------------------------------------------------
# SETTINGS
# --------------------------------------------------

CAPTURE_FILE = Path(
    "alignment_data/capture_1795119995573455010.npz"
)

CALIBRATION_FILE = "cubeeye_to_pi_calibration.npz"

HOST = "0.0.0.0"
PORT = 5002

IMAGE_WIDTH = 512
IMAGE_HEIGHT = 384

POINT_STEP = 3

# Minimum height above the chessboard plane, meters.
HEIGHT_THRESHOLD = 0.010

# Maximum height displayed, meters.
MAX_HEIGHT = 0.150


# --------------------------------------------------
# FIT CHESSBOARD PLANE
# --------------------------------------------------

def fit_board_plane(point_cloud, board_mask):

    points = point_cloud[
        (board_mask > 0)
        & np.isfinite(point_cloud).all(axis=2)
    ]

    if len(points) < 100:
        raise RuntimeError("Not enough valid board points.")

    # Iteratively reject points that do not belong
    # to the flat board surface.
    selected = points.copy()

    for _ in range(8):

        center = np.mean(selected, axis=0)

        _, _, vh = np.linalg.svd(
            selected - center,
            full_matrices=False
        )

        normal = vh[-1]
        distances = np.abs(
            (points - center) @ normal
        )

        inliers = distances < 0.004

        if np.count_nonzero(inliers) < 100:
            raise RuntimeError("Could not fit board plane.")

        selected = points[inliers]

    center = np.mean(selected, axis=0)

    _, _, vh = np.linalg.svd(
        selected - center,
        full_matrices=False
    )

    normal = vh[-1]

    # Orient the normal toward the CubeEye camera.
    # CubeEye camera origin is assumed to be (0, 0, 0).
    if np.dot(normal, -center) < 0:
        normal = -normal

    print("Board plane normal:", normal)
    print("Board plane center:", center)
    print("Plane points used:", len(selected))

    return center, normal


# --------------------------------------------------
# LOAD CALIBRATION AND REFERENCE CAPTURE
# --------------------------------------------------

calibration = np.load(CALIBRATION_FILE)

rvec = calibration["rotation_vector"]
tvec = calibration["translation_vector"]

camera_matrix = calibration["camera_matrix"]
distortion = calibration["distortion"]

reference = np.load(CAPTURE_FILE)

reference_cloud = reference["point_cloud"]
board_mask = reference["board_mask"]

board_center, board_normal = fit_board_plane(
    reference_cloud,
    board_mask
)


# --------------------------------------------------
# START CAMERAS
# --------------------------------------------------

picam2 = Picamera2()

config = picam2.create_video_configuration(
    main={
        "size": (IMAGE_WIDTH, IMAGE_HEIGHT),
        "format": "RGB888"
    }
)

picam2.configure(config)

cubeeye = CubeEyeVideoReceiver(
    host=HOST,
    port=PORT
)

print("Starting Pi camera...")
picam2.start()

time.sleep(1)

print("Starting CubeEye receiver...")
cubeeye.start()

print("Displaying elevated points. Press Q to quit.")


# --------------------------------------------------
# MAIN LOOP
# --------------------------------------------------

try:

    while True:

        frame_rgb = picam2.capture_array()

        frame = cv2.cvtColor(
            frame_rgb,
            cv2.COLOR_RGB2BGR
        )

        point_cloud = cubeeye.get_latest_point_cloud()

        if point_cloud is None:
            cv2.imshow("Elevated CubeEye points", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

            continue

        sampled = point_cloud[
            ::POINT_STEP,
            ::POINT_STEP
        ]

        points = sampled.reshape(-1, 3)

        valid = np.isfinite(points).all(axis=1)

        points = points[valid]

        # Calculate height above the board plane.
        heights = (
            points - board_center
        ) @ board_normal


        # Display elevated points in native CubeEye pixel coordinates.

        height_image = np.zeros(
            point_cloud.shape[:2],
            dtype=np.uint8
        )

        valid_cloud = np.isfinite(point_cloud).all(axis=2)

        full_heights = np.zeros(
            point_cloud.shape[:2],
            dtype=np.float32
        )

        full_heights[valid_cloud] = (
            point_cloud[valid_cloud] - board_center
        ) @ board_normal

        elevated_mask = (
            valid_cloud
            & (full_heights > HEIGHT_THRESHOLD)
            & (full_heights < MAX_HEIGHT)
        )

        height_image[elevated_mask] = 255

        cv2.imshow("CubeEye elevated points - native view", height_image)


        elevated = (
            (heights > HEIGHT_THRESHOLD)
            & (heights < MAX_HEIGHT)
        )

        points = points[elevated]
        heights = heights[elevated]

        # Transform CubeEye coordinates into Pi coordinates.
        rotation_matrix, _ = cv2.Rodrigues(rvec)

        points_pi = (
            rotation_matrix @ points.T
            + tvec.reshape(3, 1)
        ).T

        in_front = (
            np.isfinite(points_pi).all(axis=1)
            & (points_pi[:, 2] > 0.05)
        )

        points = points[in_front]
        heights = heights[in_front]

        # Project into Pi image.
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

        inside = (
            (u >= 0)
            & (u < IMAGE_WIDTH)
            & (v >= 0)
            & (v < IMAGE_HEIGHT)
        )

        u = u[inside]
        v = v[inside]

        result = frame.copy()

        for x, y in zip(u, v):
            cv2.circle(
                result,
                (x, y),
                1,
                (255, 0, 255),
                -1
            )

        cv2.putText(
            result,
            f"Elevated points: {len(u)}",
            (10, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1
        )

        cv2.putText(
            result,
            f"Height threshold: {HEIGHT_THRESHOLD * 1000:.0f} mm",
            (10, 42),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 255),
            1
        )

        cv2.imshow("Elevated CubeEye points", result)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break


finally:

    print("Stopping cameras...")

    cubeeye.stop()
    picam2.stop()

    cv2.destroyAllWindows()

    print("Stopped.")
