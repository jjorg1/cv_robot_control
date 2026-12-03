
import cv2
import numpy as np
import glob
import os

# Checkerboard configuration
CHECKERBOARD = (7, 7) # indices, counts zero
SQUARE_SIZE = 25.4  # millimeters

IMAGE_SIZE = (512, 384)
IMAGE_DIR = "calibration_images"

# Prepare the known 3D checkerboard corner locations.
object_points = np.zeros(
    (CHECKERBOARD[0] * CHECKERBOARD[1], 3),
    np.float32
)

object_points[:, :2] = np.mgrid[
    0:CHECKERBOARD[0],
    0:CHECKERBOARD[1]
].T.reshape(-1, 2)

object_points *= SQUARE_SIZE

all_object_points = []
all_image_points = []

images = glob.glob(os.path.join(IMAGE_DIR, "*.png"))

print(f"Found {len(images)} images")

criteria = (
    cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
    30,
    0.001
)

for filename in images:
    image = cv2.imread(filename)

    if image is None:
        print(f"Could not load: {filename}")
        continue

    if (image.shape[1], image.shape[0]) != IMAGE_SIZE:
        print(f"Wrong image size: {filename}")
        continue

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    found, corners = cv2.findChessboardCornersSB(
        gray,
        CHECKERBOARD,
        flags=(
            cv2.CALIB_CB_NORMALIZE_IMAGE |
            cv2.CALIB_CB_EXHAUSTIVE |
            cv2.CALIB_CB_ACCURACY
        )
    )

    if found:
        refined = corners

        all_object_points.append(object_points)
        all_image_points.append(refined)

        print(f"Accepted: {filename}")

        cv2.drawChessboardCorners(
            image,
            CHECKERBOARD,
            refined,
            found
        )

        cv2.imshow("Detected Corners", image)
        cv2.waitKey(300)

    else:
        print(f"Rejected: {filename}")

cv2.destroyAllWindows()

if len(all_object_points) < 10:
    raise RuntimeError(
        "Not enough successful images. "
        "Collect at least 10 good images."
    )

# Calculate camera intrinsics and distortion.
rms, camera_matrix, distortion, rvecs, tvecs = (
    cv2.calibrateCamera(
        all_object_points,
        all_image_points,
        IMAGE_SIZE,
        None,
        None
    )
)

np.savez(
    "pi_camera_calibration.npz",
    camera_matrix=camera_matrix,
    distortion=distortion,
    image_size=IMAGE_SIZE,
    square_size=SQUARE_SIZE,
    checkerboard=CHECKERBOARD
)

print("\nCalibration complete")
print("RMS reprojection error:", rms)
print("\nCamera matrix:")
print(camera_matrix)
print("\nDistortion coefficients:")
print(distortion)
print("\nSaved pi_camera_calibration.npz")
