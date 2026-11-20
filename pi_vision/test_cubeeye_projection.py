
import time
import cv2
import numpy as np

from picamera2 import Picamera2
from cubeeye_video_receiver import CubeEyeVideoReceiver


# --------------------------------------------------
# SETTINGS
# --------------------------------------------------

CALIBRATION_FILE = "cubeeye_to_pi_calibration.npz"

HOST = "0.0.0.0"
PORT = 5002

IMAGE_WIDTH = 512
IMAGE_HEIGHT = 384

# Subsample the CubeEye cloud to make the display clearer.
POINT_STEP = 10

# Pi camera depth range used for point coloring, in meters.
DEPTH_NEAR = 0.2
DEPTH_FAR = 1.5


# --------------------------------------------------
# LOAD CALIBRATION
# --------------------------------------------------

print("Loading camera transformation...")

calibration = np.load(CALIBRATION_FILE)

rvec = calibration["rotation_vector"]
tvec = calibration["translation_vector"]

camera_matrix = calibration["camera_matrix"]
distortion = calibration["distortion"]

print(
    "Calibration RMS:",
    float(calibration["rms_reprojection_error"]),
    "pixels"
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

print("Live projection started. Press Q to quit.")


# --------------------------------------------------
# MAIN LOOP
# --------------------------------------------------

try:

    while True:

        # Get Pi camera image.
        frame_rgb = picam2.capture_array()

        frame = cv2.cvtColor(
            frame_rgb,
            cv2.COLOR_RGB2BGR
        )

        # Get latest CubeEye XYZ point cloud.
        point_cloud = cubeeye.get_latest_point_cloud()

        if point_cloud is None:
            cv2.imshow("CubeEye projection", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

            continue

        # Subsample the point cloud.
        sampled = point_cloud[
            ::POINT_STEP,
            ::POINT_STEP
        ]

        points = sampled.reshape(-1, 3)

        # Remove invalid XYZ measurements.
        valid = np.isfinite(points).all(axis=1)

        points = points[valid]

        # Transform CubeEye points into Pi camera coordinates.
        rotation_matrix, _ = cv2.Rodrigues(rvec)

        points_pi = (
            rotation_matrix @ points.T
            + tvec.reshape(3, 1)
        ).T

        # Only retain points in front of the Pi camera.
        valid_depth = (
            np.isfinite(points_pi).all(axis=1)
            & (points_pi[:, 2] > 0.05)
        )

        points = points[valid_depth]
        points_pi = points_pi[valid_depth]

        # Project CubeEye XYZ points into Pi image pixels.
        projected, _ = cv2.projectPoints(
            points,
            rvec,
            tvec,
            camera_matrix,
            distortion
        )

        projected = projected.reshape(-1, 2)

        # Keep points inside the Pi image.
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

        depths = points_pi[inside, 2]


        # Draw sparse projected points directly over the Pi image.

        result = frame.copy()

        

        for x, y in zip(u, v):
            cv2.circle(
                result,
                (x, y),
                2,
                (255, 0, 255),
                -1
            )

        cv2.imshow("CubeEye projection", result)

        # cv2.putText(
        #     result,
        #     f"Projected points: {len(u)}",
        #     (10, 22),
        #     cv2.FONT_HERSHEY_SIMPLEX,
        #     0.5,
        #     (255, 255, 255),
        #     1
        # )

        # cv2.putText(
        #     result,
        #     "Magenta = CubeEye points | Q = quit",
        #     (10, 42),
        #     cv2.FONT_HERSHEY_SIMPLEX,
        #     0.45,
        #     (255, 255, 255),
        #     1
        # )

        # cv2.imshow("CubeEye projection", result)


        if cv2.waitKey(1) & 0xFF == ord("q"):
            break


finally:

    print("Stopping cameras...")

    cubeeye.stop()
    picam2.stop()

    cv2.destroyAllWindows()

    print("Stopped.")
