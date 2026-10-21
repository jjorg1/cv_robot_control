import threading
import time

from camera import Camera
from detector import Detector
from detection_store import DetectionStore
from tcp_server import TCPVisionServer


HOST = "0.0.0.0"
PORT = 5000


def vision_loop(camera, detector, store, stop_event):
    while not stop_event.is_set():
        frame = camera.capture_frame()
        detections = detector.detect(frame)
        store.update(detections)

def main():
    camera = Camera()
    detector = Detector()
    store = DetectionStore()
    stop_event = threading.Event()

    camera.start()

    vision_thread = threading.Thread(
        target=vision_loop,
        args=(camera, detector, store, stop_event),
        name="vision",
        daemon=True,
    )

    server = TCPVisionServer(
        host=HOST,
        port=PORT,
        detection_store=store,
    )

    vision_thread.start()

    try:
        server.serve_forever()

    except KeyboardInterrupt:
        print("Shutting down...")

    finally:
        stop_event.set()
        server.close()
        camera.stop()
        vision_thread.join(timeout=3)


if __name__ == "__main__":
    main()