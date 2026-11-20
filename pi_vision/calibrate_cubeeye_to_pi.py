
import cv2
import numpy as np
from pathlib import Path


# --------------------------------------------------
# FILES AND SETTINGS
# --------------------------------------------------

CAPTURE_FILE = Path(
    "alignment_data/capture_1795119995573455010.npz"
)

PI_IMAGE_FILE = CAPTURE_FILE.with_suffix(".png")

PI_CALIBRATION_FILE = Path("pi_camera_calibration.npz")

OUTPUT_FILE = Path("cubeeye_to_pi_calibration.npz")

CHECKERBOARD = (7, 7)

SQUARE_SIZE_MM = 38.1
BOARD_SIZE_MM = 355.6

# Number of pixels around each predicted CubeEye
# intersection used to extract its XYZ measurement.
SAMPLE_RADIUS = 4


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

print("Loading calibration capture...")

data = np.load(CAPTURE_FILE)

point_cloud = data["point_cloud"]
board_corners = data["board_corners"]
board_mask = data["board_mask"]

image = cv2.imread(str(PI_IMAGE_FILE))

if image is None:
    raise RuntimeError("Could not load Pi image.")

calibration = np.load(PI_CALIBRATION_FILE)

camera_matrix = calibration["camera_matrix"]
distortion = calibration["distortion"]

print("Pi image:", image.shape)
print("CubeEye cloud:", point_cloud.shape)


# --------------------------------------------------
# DETECT PI CHECKERBOARD
# --------------------------------------------------

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

found, corners = cv2.findChessboardCornersSB(
    gray,
    CHECKERBOARD,
    flags=cv2.CALIB_CB_NORMALIZE_IMAGE
)

if not found:
    raise RuntimeError("Could not detect all 49 Pi corners.")

image_points = corners.reshape(-1, 2).astype(np.float32)

print("Pi checkerboard corners:", len(image_points))


# --------------------------------------------------
# MAP BOARD COORDINATES TO CUBEEYE PIXELS
# --------------------------------------------------

# This capture's perimeter order is:
# top-left, bottom-left, bottom-right, top-right.
#
# Reorder to:
# top-left, top-right, bottom-right, bottom-left.

cubeeye_perimeter = np.array(
    [
        board_corners[0],
        board_corners[3],
        board_corners[2],
        board_corners[1]
    ],
    dtype=np.float32
)

# Physical outer board corners, in millimeters.
physical_perimeter = np.array(
    [
        [0.0, 0.0],
        [BOARD_SIZE_MM, 0.0],
        [BOARD_SIZE_MM, BOARD_SIZE_MM],
        [0.0, BOARD_SIZE_MM]
    ],
    dtype=np.float32
)

# Homography maps physical board coordinates
# to CubeEye pixel coordinates.

homography = cv2.getPerspectiveTransform(
    physical_perimeter,
    cubeeye_perimeter
)


# --------------------------------------------------
# GENERATE THE 49 PHYSICAL CORNER LOCATIONS
# --------------------------------------------------

physical_points = []

for row in range(7):
    for col in range(7):

        x = 25.4 + col * SQUARE_SIZE_MM
        y = 25.4 + row * SQUARE_SIZE_MM

        physical_points.append([x, y])

physical_points = np.array(
    physical_points,
    dtype=np.float32
)

# Convert physical board coordinates to CubeEye pixels.

cubeeye_pixels = cv2.perspectiveTransform(
    physical_points.reshape(-1, 1, 2),
    homography
).reshape(-1, 2)


# --------------------------------------------------
# EXTRACT XYZ FROM CUBEEYE POINT CLOUD
# --------------------------------------------------

object_points = []

for i, (px, py) in enumerate(cubeeye_pixels):

    cx = int(round(px))
    cy = int(round(py))

    x1 = max(0, cx - SAMPLE_RADIUS)
    x2 = min(point_cloud.shape[1], cx + SAMPLE_RADIUS + 1)

    y1 = max(0, cy - SAMPLE_RADIUS)
    y2 = min(point_cloud.shape[0], cy + SAMPLE_RADIUS + 1)

    patch = point_cloud[y1:y2, x1:x2]

    mask_patch = board_mask[y1:y2, x1:x2] > 0

    valid = (
        np.isfinite(patch).all(axis=2)
        & (patch[:, :, 2] > 0.1)
        & mask_patch
    )

    samples = patch[valid]

    if len(samples) < 3:
        raise RuntimeError(
            f"Not enough valid CubeEye points at corner {i}."
        )

    # Median reduces local measurement noise.
    xyz = np.median(samples, axis=0)

    object_points.append(xyz)

object_points = np.array(
    object_points,
    dtype=np.float32
)

print("CubeEye XYZ points:", len(object_points))


# --------------------------------------------------
# CALCULATE CUBEEYE-TO-PI TRANSFORMATION
# --------------------------------------------------

# CubeEye coordinates are in meters.
# Pi image coordinates are in pixels.

success, rvec, tvec = cv2.solvePnP(
    object_points,
    image_points,
    camera_matrix,
    distortion,
    flags=cv2.SOLVEPNP_ITERATIVE
)

if not success:
    raise RuntimeError("solvePnP failed.")

# Refine the solution using all 49 correspondences.

rvec, tvec = cv2.solvePnPRefineLM(
    object_points,
    image_points,
    camera_matrix,
    distortion,
    rvec,
    tvec
)

rotation_matrix, _ = cv2.Rodrigues(rvec)


# --------------------------------------------------
# CHECK REPROJECTION ERROR
# --------------------------------------------------

projected_points, _ = cv2.projectPoints(
    object_points,
    rvec,
    tvec,
    camera_matrix,
    distortion
)

projected_points = projected_points.reshape(-1, 2)

errors = np.linalg.norm(
    projected_points - image_points,
    axis=1
)

rms_error = np.sqrt(np.mean(errors ** 2))

print("\n--------------------------------")
print("CALIBRATION RESULTS")
print("--------------------------------")

print("RMS reprojection error:", round(float(rms_error), 3), "pixels")
print("Mean error:", round(float(np.mean(errors)), 3), "pixels")
print("Maximum error:", round(float(np.max(errors)), 3), "pixels")

print("\nRotation matrix:")
print(rotation_matrix)

print("\nTranslation vector (meters):")
print(tvec.reshape(3))


# --------------------------------------------------
# CHECK THAT POINTS ARE IN FRONT OF PI CAMERA
# --------------------------------------------------

points_in_pi = (
    rotation_matrix @ object_points.T
    + tvec
).T

if np.any(points_in_pi[:, 2] <= 0):
    raise RuntimeError(
        "Some points are behind the Pi camera. "
        "Check corner ordering."
    )


# --------------------------------------------------
# DISPLAY CORRESPONDENCE AND PROJECTION
# --------------------------------------------------

display = image.copy()

for i, (actual, projected) in enumerate(
    zip(image_points, projected_points)
):

    ax, ay = np.round(actual).astype(int)
    px, py = np.round(projected).astype(int)

    # Actual Pi checkerboard corner: green.
    cv2.circle(
        display,
        (ax, ay),
        4,
        (0, 255, 0),
        -1
    )

    # Projected CubeEye corner: red.
    cv2.circle(
        display,
        (px, py),
        4,
        (0, 0, 255),
        -1
    )

    cv2.putText(
        display,
        str(i),
        (ax + 4, ay - 4),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.35,
        (255, 255, 0),
        1
    )

cv2.putText(
    display,
    "Green = Pi corner | Red = projected CubeEye point",
    (10, 25),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.55,
    (255, 255, 255),
    1
)

cv2.imshow("CubeEye to Pi calibration", display)

print("\nPress any key to close the projection window.")

cv2.waitKey(0)
cv2.destroyAllWindows()


# --------------------------------------------------
# SAVE TRANSFORMATION
# --------------------------------------------------

np.savez(
    OUTPUT_FILE,
    rotation_matrix=rotation_matrix,
    rotation_vector=rvec,
    translation_vector=tvec,
    camera_matrix=camera_matrix,
    distortion=distortion,
    rms_reprojection_error=rms_error,
    object_points=object_points,
    image_points=image_points,
    projected_points=projected_points
)

print("\nSaved calibration to:", OUTPUT_FILE)
