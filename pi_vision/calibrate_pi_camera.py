
import cv2
import os
from camera import Camera

SAVE_DIR = "calibration_images"
IMAGE_SIZE = (512, 384)

os.makedirs(SAVE_DIR, exist_ok=True)

camera = Camera()

camera.start()

image_count = len([
    f for f in os.listdir(SAVE_DIR)
    if f.endswith(".png")
])

print("Camera calibration image capture")
print("SPACE = capture image")
print("Q = quit")

try:
    while True:
        frame = camera.capture_frame()

        display = frame.copy()

        cv2.putText(
            display,
            f"Images: {image_count}",
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        cv2.imshow("Calibration Capture", display)

        key = cv2.waitKey(1) & 0xFF

        if key == ord(" "):
            filename = os.path.join(
                SAVE_DIR,
                f"calibration_{image_count:03d}.png"
            )

            cv2.imwrite(filename, frame)
            image_count += 1
            print(f"Saved: {filename}")

        elif key == ord("q"):
            break

finally:
    camera.stop()
    cv2.destroyAllWindows()
