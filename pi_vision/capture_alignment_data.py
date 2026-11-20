
import os
import time
import cv2
import numpy as np

from picamera2 import Picamera2
from cubeeye_video_receiver import CubeEyeVideoReceiver

from calibrate_board_detection import (
    detect_board,
    colorize_point_cloud,
)

# --------------------------------------------------
# Configuration
# --------------------------------------------------

HOST = "0.0.0.0"
PORT = 5002

IMAGE_SIZE = (512, 384)
HEIGHT_THRESHOLD_MM = 7.0

SAVE_DIR = "alignment_data"
os.makedirs(SAVE_DIR, exist_ok=True)


# --------------------------------------------------
# Main
# --------------------------------------------------

def main():

    camera = Picamera2()

    camera.configure(
        camera.create_preview_configuration(
            main={
                "size": IMAGE_SIZE,
                "format": "RGB888",
            }
        )
    )

    cubeeye = CubeEyeVideoReceiver(
        host=HOST,
        port=PORT,
    )

    print("Starting Pi camera...")
    camera.start()

    print("Starting CubeEye receiver...")
    cubeeye.start()

    capture_count = 0

    print()
    print("Camera Alignment Data Capture")
    print("-----------------------------")
    print("SPACE : Save paired capture")
    print("Q     : Quit")
    print()

    try:

        while True:

            # Get latest CubeEye point cloud.
            point_cloud = cubeeye.get_latest_point_cloud()

            if point_cloud is None:
                time.sleep(0.05)
                continue

            point_cloud = point_cloud.copy()

            # Capture Pi camera image.
            pi_image = camera.capture_array()

            # Detect board using existing CubeEye algorithm.
            corners, board_mask, plane = detect_board(
                point_cloud,
                HEIGHT_THRESHOLD_MM,
            )

            # ------------------------------------------
            # CubeEye display
            # ------------------------------------------

            cloud_display = colorize_point_cloud(
                point_cloud
            )

            if corners is not None:

                cv2.polylines(
                    cloud_display,
                    [corners.astype(np.int32)],
                    True,
                    (0, 255, 0),
                    2,
                )

                for i, corner in enumerate(corners):

                    x, y = corner

                    cv2.circle(
                        cloud_display,
                        (int(x), int(y)),
                        5,
                        (0, 0, 255),
                        -1,
                    )

                    cv2.putText(
                        cloud_display,
                        str(i + 1),
                        (int(x) + 8, int(y) - 8),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (255, 255, 255),
                        1,
                    )

                status = "BOARD DETECTED"

            else:
                status = "BOARD NOT DETECTED"

            cv2.putText(
                cloud_display,
                status,
                (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0) if corners is not None else (0, 0, 255),
                2,
            )

            # ------------------------------------------
            # Pi camera display
            # ------------------------------------------

            pi_display = pi_image.copy()

            cv2.putText(
                pi_display,
                f"Saved captures: {capture_count}",
                (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
            )

            cv2.imshow("Pi Camera", pi_display)
            cv2.imshow("CubeEye", cloud_display)

            if board_mask is not None:
                cv2.imshow(
                    "CubeEye Board Mask",
                    board_mask * 255,
                )

            # ------------------------------------------
            # Keyboard controls
            # ------------------------------------------

            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), ord("Q"), 27):
                break

            elif key == ord(" "):

                if corners is None:
                    print("Board not detected. Capture skipped.")
                    continue

                timestamp = time.time_ns()

                base_name = f"capture_{timestamp}"

                image_path = os.path.join(
                    SAVE_DIR,
                    base_name + ".png",
                )

                cloud_path = os.path.join(
                    SAVE_DIR,
                    base_name + ".npz",
                )

                # Save Pi image.
                cv2.imwrite(
                    image_path,
                    pi_image,
                )

                # Save CubeEye data and detection results.
                normal, d = plane

                np.savez_compressed(
                    cloud_path,
                    point_cloud=point_cloud,
                    board_corners=corners,
                    board_mask=board_mask,
                    plane_normal=normal,
                    plane_d=d,
                    height_threshold_mm=HEIGHT_THRESHOLD_MM,
                )

                capture_count += 1

                print(f"\nSaved capture {capture_count}")
                print("Image:", image_path)
                print("Cloud:", cloud_path)
                print("Board corners:")
                print(corners)

    except KeyboardInterrupt:
        print("\nStopping capture...")

    finally:

        camera.stop()
        cubeeye.stop()
        cv2.destroyAllWindows()

        print(f"\nSaved {capture_count} captures.")


if __name__ == "__main__":
    main()
