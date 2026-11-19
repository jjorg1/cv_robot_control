from picamera2 import Picamera2

def crop_frame(frame, center_x, center_y, crop_width, crop_height):
    height, width = frame.shape[:2]

    # calculate crop boundaries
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


class Camera:
    def __init__(
            self, 
            size=(640, 480),
            exposure_time=15000,
            analogue_gain=2.0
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
