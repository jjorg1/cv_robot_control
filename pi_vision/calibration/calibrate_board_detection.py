
import time
import cv2
import numpy as np

from cubeeye_video_receiver import CubeEyeVideoReceiver
from pi_vision.calibration.corner_order import order_corners


# --------------------------------------------------
# Configuration
# --------------------------------------------------

HOST = "0.0.0.0"
PORT = 5002

# Expected board dimensions.
# BOARD_SIZE_METERS = 10 * 10 * 0.0254

# How far above the table the board surface must be,
# measured along the table-plane normal.
DEFAULT_HEIGHT_THRESHOLD_MM = 5.0

# Fraction of image width/height used to estimate
# the table plane from the outer image border.
TABLE_BORDER_FRACTION = 0.08

# Minimum connected-component area, in pixels.
MIN_BOARD_AREA = 300

# Display scaling.
DISPLAY_SCALE = 1.0


# --------------------------------------------------
# Fit a plane to XYZ points
# --------------------------------------------------

def fit_plane(points):
    """
    Fit a plane to XYZ points using iterative
    outlier rejection.

    Returns:
        normal: Plane normal vector.
        d:      Plane offset.

    Plane equation:
        normal . point + d = 0
    """

    points = points.reshape(-1, 3)

    points = points[
        np.isfinite(points).all(axis=1)
    ]

    if len(points) < 100:
        return None, None

    # Limit the number of points used for fitting.
    if len(points) > 30000:
        indices = np.linspace(
            0,
            len(points) - 1,
            30000,
            dtype=int,
        )
        points = points[indices]

    inliers = points

    for _ in range(6):

        if len(inliers) < 100:
            return None, None

        center = np.mean(inliers, axis=0)

        centered = inliers - center

        _, _, vh = np.linalg.svd(
            centered,
            full_matrices=False,
        )

        normal = vh[-1]

        # Make the normal point generally toward
        # the CubeEye's positive Z direction.
        if normal[2] < 0:
            normal = -normal

        d = -np.dot(normal, center)

        distances = np.abs(
            points @ normal + d
        )

        median = np.median(distances)

        mad = np.median(
            np.abs(distances - median)
        )

        threshold = max(
            0.002,
            median + 3.0 * 1.4826 * mad,
        )

        new_inliers = points[
            distances < threshold
        ]

        if len(new_inliers) == len(inliers):
            break

        inliers = new_inliers

    return normal, d


# --------------------------------------------------
# Estimate the surrounding table plane
# --------------------------------------------------

def estimate_table_plane(point_cloud):

    height, width = point_cloud.shape[:2]

    border_size = max(
        5,
        int(min(height, width) * TABLE_BORDER_FRACTION),
    )

    border_mask = np.zeros(
        (height, width),
        dtype=bool,
    )

    border_mask[:border_size, :] = True
    border_mask[-border_size:, :] = True
    border_mask[:, :border_size] = True
    border_mask[:, -border_size:] = True

    points = point_cloud[border_mask]

    valid = (
        np.isfinite(points).all(axis=1)
        & (points[:, 2] > 0)
    )

    points = points[valid]

    return fit_plane(points)


# --------------------------------------------------
# Find chessboard using its height difference
# --------------------------------------------------

def detect_board(point_cloud, height_threshold_mm):

    height, width = point_cloud.shape[:2]

    normal, d = estimate_table_plane(point_cloud)

    if normal is None:
        return None, None, None

    # Calculate signed distance from every XYZ point
    # to the estimated table plane.
    distances = (
        np.einsum(
            "ijk,k->ij",
            point_cloud,
            normal,
        )
        + d
    )

    valid = (
        np.isfinite(point_cloud).all(axis=2)
        & (point_cloud[:, :, 2] > 0)
    )

    # The chessboard is closer to the camera than
    # the surrounding table.
    threshold = height_threshold_mm / 1000.0

    board_mask = (
        valid
        & (distances < -threshold)
    ).astype(np.uint8)

    # Clean up isolated points and small gaps.
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (7, 7),
    )

    board_mask = cv2.morphologyEx(
        board_mask,
        cv2.MORPH_CLOSE,
        kernel,
        iterations=2,
    )

    board_mask = cv2.morphologyEx(
        board_mask,
        cv2.MORPH_OPEN,
        kernel,
        iterations=1,
    )

    # Find connected regions.
    count, labels, stats, centroids = (
        cv2.connectedComponentsWithStats(
            board_mask,
            connectivity=8,
        )
    )

    if count <= 1:
        return None, board_mask, (normal, d)

    # Ignore background (label 0).
    areas = stats[1:, cv2.CC_STAT_AREA]

    largest_label = 1 + np.argmax(areas)

    largest_area = stats[
        largest_label,
        cv2.CC_STAT_AREA,
    ]

    if largest_area < MIN_BOARD_AREA:
        return None, board_mask, (normal, d)

    # Keep only the largest component.
    board_mask = (
        labels == largest_label
    ).astype(np.uint8)

    contours, _ = cv2.findContours(
        board_mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    if not contours:
        return None, board_mask, (normal, d)

    contour = max(
        contours,
        key=cv2.contourArea,
    )

    perimeter = cv2.arcLength(
        contour,
        True,
    )

    # Approximate the perimeter as a quadrilateral.
    polygon = cv2.approxPolyDP(
        contour,
        0.02 * perimeter,
        True,
    )

    if len(polygon) == 4:
        corners = polygon.reshape(4, 2)

    else:
        # Fallback for noisy or irregular boundaries.
        rectangle = cv2.minAreaRect(contour)

        corners = cv2.boxPoints(
            rectangle
        ).astype(np.int32)

    corners = order_corners(corners)

    return corners, board_mask, (normal, d)


# --------------------------------------------------
# Colorize CubeEye Z measurements
# --------------------------------------------------

def colorize_point_cloud(point_cloud):

    depth = point_cloud[:, :, 2]

    valid = (
        np.isfinite(depth)
        & (depth > 0)
    )

    display = np.zeros(
        depth.shape,
        dtype=np.uint8,
    )

    if not np.any(valid):
        return cv2.cvtColor(
            display,
            cv2.COLOR_GRAY2BGR,
        )

    values = depth[valid]

    low = np.percentile(values, 2)
    high = np.percentile(values, 98)

    if high <= low:
        high = low + 0.001

    normalized = np.clip(
        (depth - low) / (high - low),
        0,
        1,
    )

    display[valid] = (
        normalized[valid] * 255
    ).astype(np.uint8)

    color = cv2.applyColorMap(
        display,
        cv2.COLORMAP_TURBO,
    )

    color[~valid] = 0

    return color


# --------------------------------------------------
# Display board detection
# --------------------------------------------------

def display_results(
    point_cloud,
    corners,
    board_mask,
    plane,
    height_threshold_mm,
):

    color = colorize_point_cloud(
        point_cloud
    )

    if corners is not None:

        corners = corners.astype(
            np.int32
        )

        cv2.polylines(
            color,
            [corners],
            True,
            (0, 255, 0),
            3,
        )

        for i, corner in enumerate(corners):

            x, y = corner

            cv2.circle(
                color,
                (int(x), int(y)),
                6,
                (0, 0, 255),
                -1,
            )

            cv2.putText(
                color,
                str(i + 1),
                (int(x) + 8, int(y) - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
            )

        cv2.putText(
            color,
            "BOARD DETECTED",
            (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2,
        )

    else:

        cv2.putText(
            color,
            "BOARD NOT DETECTED",
            (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2,
        )

    cv2.putText(
        color,
        "Height threshold: {:.1f} mm".format(
            height_threshold_mm
        ),
        (15, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2,
    )

    if plane is not None:

        normal, d = plane

        cv2.putText(
            color,
            "Table normal: {:.2f}, {:.2f}, {:.2f}".format(
                normal[0],
                normal[1],
                normal[2],
            ),
            (15, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 255),
            1,
        )

    cv2.imshow(
        "CubeEye Board Detection",
        color,
    )

    if board_mask is not None:

        mask_display = (
            board_mask * 255
        ).astype(np.uint8)

        cv2.imshow(
            "Board Detection Mask",
            mask_display,
        )


# --------------------------------------------------
# Main
# --------------------------------------------------

def main():

    cubeeye = CubeEyeVideoReceiver(
        host=HOST,
        port=PORT,
    )

    height_threshold_mm = (
        DEFAULT_HEIGHT_THRESHOLD_MM
    )

    print()
    print("CubeEye Chessboard Detection")
    print("----------------------------")
    print("Waiting for CubeEye connection...")
    print()
    print("Controls:")
    print("  + / = : Increase height threshold")
    print("  -     : Decrease height threshold")
    print("  Q     : Quit")
    print()

    cubeeye.start()

    try:

        while True:

            point_cloud = (
                cubeeye.get_latest_point_cloud()
            )

            if point_cloud is None:
                time.sleep(0.1)
                continue

            if (
                point_cloud.ndim != 3
                or point_cloud.shape[2] != 3
            ):
                print(
                    "Unexpected point cloud shape:",
                    point_cloud.shape,
                )
                time.sleep(0.1)
                continue

            corners, board_mask, plane = detect_board(
                point_cloud,
                height_threshold_mm,
            )

            display_results(
                point_cloud,
                corners,
                board_mask,
                plane,
                height_threshold_mm,
            )

            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), ord("Q"), 27):
                break

            elif key in (ord("+"), ord("=")):
                height_threshold_mm = min(
                    height_threshold_mm + 1.0,
                    30.0,
                )

                print(
                    "Height threshold:",
                    height_threshold_mm,
                    "mm",
                )

            elif key == ord("-"):
                height_threshold_mm = max(
                    height_threshold_mm - 1.0,
                    1.0,
                )

                print(
                    "Height threshold:",
                    height_threshold_mm,
                    "mm",
                )

    except KeyboardInterrupt:
        print("\nStopping calibration test...")

    finally:
        cubeeye.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
