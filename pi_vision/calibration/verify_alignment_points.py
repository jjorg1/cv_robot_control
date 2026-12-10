
import cv2
import numpy as np
from pathlib import Path

from pi_vision.calibration.corner_order import order_checkerboard_points, order_corners


# --------------------------------------------------
# SETTINGS
# --------------------------------------------------

CAPTURE_DIR = Path("alignment_data")
PI_CALIBRATION_FILE = Path("pi_camera_calibration.npz")

CHECKERBOARD = (7, 7)  # Internal corners
SQUARE_SIZE_MM = 25.4
BOARD_SIZE_MM = 254


# --------------------------------------------------
# LOAD CAPTURE
# --------------------------------------------------

captures = sorted(CAPTURE_DIR.glob("capture_*.npz"))

if not captures:
    raise RuntimeError("No saved CubeEye captures found.")

capture_file = captures[-1]
image_file = capture_file.with_suffix(".png")

print("Loading:", capture_file)

data = np.load(capture_file)

point_cloud = data["point_cloud"]
board_corners = order_corners(data["board_corners"])
board_mask = data["board_mask"]

image = cv2.imread(str(image_file))

if image is None:
    raise RuntimeError(f"Could not load Pi image: {image_file}")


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
    raise RuntimeError("Could not detect the complete 7x7 checkerboard.")

print(f"Detected {len(corners)} checkerboard corners.")

image_points = order_checkerboard_points(corners, CHECKERBOARD)

# Refine/display in the original image coordinate system.
display = image.copy()

cv2.drawChessboardCorners(
    display,
    CHECKERBOARD,
    image_points.reshape(-1, 1, 2),
    found
)

for index in (0, 6, 48, 42):
    x, y = np.round(image_points[index]).astype(int)
    cv2.putText(
        display,
        str(index),
        (x + 5, y - 5),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 255, 255),
        1,
    )

cv2.imshow("Pi checkerboard detection", display)


# --------------------------------------------------
# DISPLAY CUBE EYE BOARD PERIMETER
# --------------------------------------------------

cloud_display = np.zeros(
    (point_cloud.shape[0], point_cloud.shape[1], 3),
    dtype=np.uint8
)

# Simple visualization of the board mask.
cloud_display[board_mask > 0] = (0, 180, 0)

# Convert CubeEye pixel corners to integer coordinates.
for i, corner in enumerate(board_corners):
    x, y = np.round(corner).astype(int)

    cv2.circle(
        cloud_display,
        (x, y),
        6,
        (0, 0, 255),
        -1
    )

    cv2.putText(
        cloud_display,
        str(i + 1),
        (x + 8, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )

cv2.imshow("CubeEye board perimeter", cloud_display)


# --------------------------------------------------
# SHOW POINT CLOUD INFORMATION
# --------------------------------------------------

print("\nCubeEye point cloud:")
print("Shape:", point_cloud.shape)
print("XYZ at center:", point_cloud[
    point_cloud.shape[0] // 2,
    point_cloud.shape[1] // 2
])

print("\nBoard perimeter corners:")
for i, corner in enumerate(board_corners):
    print(f"{i + 1}: pixel {corner}")


print("\nPress any key to close the windows.")

cv2.waitKey(0)
cv2.destroyAllWindows()
