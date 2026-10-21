from picamera2 import Picamera2


class Camera:
    def __init__(self, size=(640, 480)):
        self.picam2 = Picamera2()
        self.config = self.picam2.create_still_configuration(
            main={"size": size, "format": "RGB888"}
        )
        self.started = False

    def start(self):
        self.picam2.configure(self.config)
        self.picam2.start()
        self.started = True

    def capture_frame(self):
        if not self.started:
            raise RuntimeError("Camera not started")
        return self.picam2.capture_array()

    def stop(self):
        if self.started:
            self.picam2.stop()
            self.started = False