
import time
import cv2
import numpy as np

from collections import deque

from cubeeye_video_receiver import CubeEyeVideoReceiver
from calibrate_board_detection import (
    detect_board,
    colorize_point_cloud,
    DEFAULT_HEIGHT_THRESHOLD_MM,
    HOST,
    PORT,
)


# --------------------------------------------------
# Configuration
# --------------------------------------------------

HEIGHT_THRESHOLD_MM = 7.0

# Distance to move inward from each detected corner.
SAMPLE_INSET_PIXELS = 12

# Radius of the sample region.
SAMPLE_RADIUS = 6

# Number of frames used for stability measurements.
HISTORY_LENGTH = 30


# --------------------------------------------------
# Order the four corners
# --------------------------------------------------

def order_corners(corners):

    corners = np.asarray(corners, dtype=np.float32)

    center = np.mean(corners, axis=0)

    # Sort clockwise around the center.
    angles = np.arctan2(
        corners[:, 1] - center[1],
        corners[:, 0] - center[0]
    )

    ordered = corners[np.argsort(angles)]

    # Start with the corner nearest the top-left.
    start = np.argmin(
        ordered[:, 0] + ordered[:, 1]
    )

    ordered = np.roll(
        ordered,
        -start,
        axis=0
    )

    return ordered.astype(np.int32)


# --------------------------------------------------
# Get XYZ measurement near a corner
# --------------------------------------------------

def sample_corner_xyz(
    point_cloud,
    board_mask,
    corner
):

    height, width = board_mask.shape

    x, y = corner

    # Move inward toward the center of the board.
    center = np.array([
        width / 2,
        height / 2
    ])

    direction = center - np.array([x, y])

    length = np.linalg.norm(direction)

    if length == 0:
        return None

    direction /= length

    sample_center = (
        np.array([x, y])
        + direction * SAMPLE_INSET_PIXELS
    )

    sx, sy = sample_center.astype(int)

    x1 = max(0, sx - SAMPLE_RADIUS)
    x2 = min(width, sx + SAMPLE_RADIUS + 1)

    y1 = max(0, sy - SAMPLE_RADIUS)
    y2 = min(height, sy + SAMPLE_RADIUS + 1)

    region = point_cloud[y1:y2, x1:x2]
    mask = board_mask[y1:y2, x1:x2].astype(bool)

    valid = (
        mask
        & np.isfinite(region).all(axis=2)
        & (region[:, :, 2] > 0)
    )

    points = region[valid]

    if len(points) < 5:
        return None

    # Median reduces the effect of noisy depth measurements.
    return np.median(points, axis=0)


# --------------------------------------------------
# Measure all four corners
# --------------------------------------------------

def measure_corners(point_cloud, board_mask, corners):

    ordered = order_corners(corners)

    measurements = []

    for corner in ordered:

        xyz = sample_corner_xyz(
            point_cloud,
            board_mask,
            corner
        )

        measurements.append(xyz)

    return ordered, measurements


# --------------------------------------------------
# Display results
# --------------------------------------------------

def display_results(
    point_cloud,
    corners,
    measurements,
    history
):

    display = colorize_point_cloud(point_cloud)

    if corners is None:
        cv2.putText(
            display,
            "BOARD NOT DETECTED",
            (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2
        )

        cv2.imshow("Board Corner Calibration", display)
        return

    cv2.polylines(
        display,
        [corners],
        True,
        (0, 255, 0),
        2
    )

    for i, (corner, xyz) in enumerate(
        zip(corners, measurements)
    ):

        x, y = corner

        cv2.circle(
            display,
            (int(x), int(y)),
            6,
            (0, 0, 255),
            -1
        )

        cv2.putText(
            display,
            str(i + 1),
            (int(x) + 8, int(y) - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        if xyz is not None:

            text = (
                f"{i+1}: "
                f"X={xyz[0]:.4f} "
                f"Y={xyz[1]:.4f} "
                f"Z={xyz[2]:.4f}"
            )

            cv2.putText(
                display,
                text,
                (15, 120 + i * 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (255, 255, 255),
                1
            )

            if len(history[i]) > 1:

                samples = np.array(history[i])

                std_mm = np.std(
                    samples,
                    axis=0
                ) * 1000

                stability = np.linalg.norm(std_mm)

                cv2.putText(
                    display,
                    f"Corner {i+1} variation: "
                    f"{stability:.2f} mm",
                    (15, 230 + i * 25),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (255, 255, 255),
                    1
                )

        else:

            cv2.putText(
                display,
                f"{i+1}: No valid XYZ sample",
                (15, 120 + i * 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (0, 0, 255),
                1
            )

    cv2.imshow("Board Corner Calibration", display)


# --------------------------------------------------
# Main
# --------------------------------------------------

def main():

    cubeeye = CubeEyeVideoReceiver(
        host=HOST,
        port=PORT
    )

    histories = [
        deque(maxlen=HISTORY_LENGTH)
        for _ in range(4)
    ]

    latest_corners = None
    latest_measurements = None

    print()
    print("CubeEye Board Corner Calibration")
    print("--------------------------------")
    print("Height threshold:", HEIGHT_THRESHOLD_MM, "mm")
    print()
    print("Controls:")
    print("  S : Print current corner measurements")
    print("  Q : Quit")
    print()

    cubeeye.start()

    try:

        while True:

            point_cloud = cubeeye.get_latest_point_cloud()

            if point_cloud is None:
                time.sleep(0.05)
                continue

            corners, board_mask, plane = detect_board(
                point_cloud,
                HEIGHT_THRESHOLD_MM
            )

            if corners is not None:

                ordered, measurements = measure_corners(
                    point_cloud,
                    board_mask,
                    corners
                )

                latest_corners = ordered
                latest_measurements = measurements

                for i, xyz in enumerate(measurements):

                    if xyz is not None:
                        histories[i].append(xyz)

            display_results(
                point_cloud,
                latest_corners if corners is not None else None,
                latest_measurements if corners is not None else None,
                histories
            )

            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), ord("Q"), 27):
                break

            elif key in (ord("s"), ord("S")):

                if latest_measurements is None:
                    print("No board measurements available.")
                    continue

                print()
                print("Current board corner measurements")
                print("----------------------------------")

                for i, xyz in enumerate(latest_measurements):

                    if xyz is None:
                        print(f"Corner {i+1}: No valid measurement")
                    else:
                        print(
                            f"Corner {i+1}: "
                            f"X={xyz[0]:.6f} m, "
                            f"Y={xyz[1]:.6f} m, "
                            f"Z={xyz[2]:.6f} m"
                        )

                print()

    except KeyboardInterrupt:
        pass

    finally:

        cubeeye.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
