import threading
import time
import cv2

from camera import Camera
from detector import Detector
from detection_store import DetectionStore
from tcp_server import TCPVisionServer


HOST = "192.168.50.1"
PORT = 5000


def vision_loop(camera, detector, store, stop_event):
    while not stop_event.is_set():
        frame = camera.capture_frame()
        detections, preview = detector.detect(frame)
        
        store.update(detections)

        cv2.imshow("Raspberry Pi Camera", preview)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            stop_event.set()
            break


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

    print("starting server...")
    server = TCPVisionServer(
        host=HOST,
        port=PORT,
        detection_store=store,
    )
    print("server started")
    vision_thread.start()

    try:
        server.serve_forever()

    except KeyboardInterrupt:
        print("Shutting down...")

    finally:
        print("signalling vision thread to stop...")
        stop_event.set()

        print("waiting for vision thread...")
        vision_thread.join(timeout=3)

        if vision_thread.is_alive():
            print(
                "WARNING: vision thread is still running. "
                "Not stopping camera while it may be in use."
            )
        else:
            print("Vision thread stopped.")
            camera.stop()
            print("Camera stopped.")

        print("Closing server...")
        server.close()
        print("Server closed.")
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()