import os

import cv2
from picamera2 import Picamera2


def crop_frame(frame, center_x, center_y, crop_width, crop_height):
    height, width = frame.shape[:2]

    x1 = int(center_x - crop_width / 2)
    y1 = int(center_y - crop_height / 2)

    x2 = x1 + crop_width
    y2 = y1 + crop_height

    # Keep crop inside image boundaries
    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(width, x2)
    y2 = min(height, y2)

    return frame[y1:y2, x1:x2]


def imageloop(picam):
    training_dir = os.path.join(os.path.dirname(__file__), "training_data1", "images")
    os.makedirs(training_dir, exist_ok=True)
    next_file_number = filestart()
    print("Press Enter to capture an image; press q or Esc to quit.")

    try:
        while True:
            frame = picam.capture_frame()
            cv2.imshow("Camera Preview", frame)
            key = cv2.waitKey(1) & 0xFF

            if key in (10, 13):
                filename = f"image_{next_file_number}.jpg"
                image_path = os.path.join(training_dir, filename)
                if not cv2.imwrite(image_path, frame):
                    raise OSError(f"Could not save image to {image_path}")
                print(f"Captured {filename}")
                next_file_number += 1
            elif key in (ord("q"), 27):
                break
    finally:
        cv2.destroyAllWindows()


def filestart():
    training_dir = os.path.join(os.path.dirname(__file__), "training_data1", "images")
    numbers = []
    for name in os.listdir(training_dir):
        if name.startswith("image_") and name.endswith(".jpg"):
            number = name[6:-4]
            if number.isdigit():
                numbers.append(int(number))
    return max(numbers, default=-1) + 1


class Camera:
    def __init__(
        self,
        size=(640, 480),
        exposure_time=15000,
        analogue_gain=2.0,
    ):
        self.picam2 = Picamera2()
        self.config = self.picam2.create_still_configuration(
            main={"size": size, "format": "RGB888"},
        )

        self.exposure_time = exposure_time
        self.analogue_gain = analogue_gain
        self.started = False

    def start(self):
        self.picam2.configure(self.config)
        self.picam2.start()

        self.picam2.set_controls({
            "AeEnable": False,
            "ExposureTime": self.exposure_time,
            "AnalogueGain": self.analogue_gain,
        })

        self.started = True

    def set_exposure(self, exposure_time):
        self.exposure_time = exposure_time

        if self.started:
            self.picam2.set_controls({
                "ExposureTime": exposure_time
            })

    def set_gain(self, gain):
        self.analogue_gain = gain

        if self.started:
            self.picam2.set_controls({
                "AnalogueGain": gain
            })

    def capture_frame(self):
        if not self.started:
            raise RuntimeError("Camera not started")
        frame = self.picam2.capture_array()

        cropped_frame = crop_frame(
            frame,
            center_x=315,
            center_y=200,
            crop_width=512,
            crop_height=384,
        )

        return cropped_frame

    def stop(self):
        if self.started:
            self.picam2.stop()
            self.started = False


def main():
    picam = Camera()
    try:
        picam.start()
        imageloop(picam)
    except KeyboardInterrupt:
        print("\nShutting down...")
    finally:
        picam.stop()

if __name__ == "__main__":
    main()
