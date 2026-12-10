import threading
import time
import numpy as np
from pathlib import Path

from camera import Camera
from depth_display import measure_mask_depths
from detector import Detector
from detection_store import DetectionStore
from display import VisionDisplay
from tcp_server import TCPVisionServer

from cubeeye_video_receiver import CubeEyeVideoReceiver


HOST = "192.168.50.1"
PORT = 5000
CALIBRATION_FILE = (
    Path(__file__).resolve().parent.parent
    / "cubeeye_to_pi_calibration.npz"
)


def load_calibration(calibration_file=CALIBRATION_FILE):
    """Load the calibrated CubeEye-to-Pi camera projection."""

    calibration = np.load(calibration_file)

    return {
        "rvec": calibration["rotation_vector"],
        "tvec": calibration["translation_vector"],
        "camera_matrix": calibration["camera_matrix"],
        "distortion": calibration["distortion"],
    }


def vision_loop(
    camera,
    detector,
    store,
    cubeeye,
    stop_event,
    calibration,
    display,
):
    display.open()

    while not stop_event.is_set():

        # Normal camera image
        frame = camera.capture_frame()

        # Run existing YOLO detection.
        detections, segmentation_masks = detector.detect(frame)

        # Get newest CubeEye point cloud without blocking.
        point_cloud = cubeeye.get_latest_point_cloud()

        detections = measure_mask_depths(
            detections,
            point_cloud,
            segmentation_masks,
        )

        store.update(detections)
        detections = store.get_all()

        if display.show(
            frame,
            detections,
            point_cloud,
            calibration,
            segmentation_masks,
        ):
            stop_event.set()
            break


def main():

    camera = Camera()
    detector = Detector()
    store = DetectionStore()
    calibration = load_calibration()

    stop_event = threading.Event()

    cubeeye = CubeEyeVideoReceiver(
        host="0.0.0.0",
        port=5002,
    )

    server = None
    display = None
    vision_thread = None
    server_thread = None

    try:

        print("Starting normal camera...")
        camera.start()

        print("Starting CubeEye video receiver...")
        cubeeye.start()

        print("Starting vision server...")
        display = VisionDisplay()

        server = TCPVisionServer(
            host=HOST,
            port=PORT,
            detection_store=store,
        )

        server_thread = threading.Thread(
            target=server.serve_forever,
            name="vision-server",
            daemon=True,
        )

        server_thread.start()

        print("Vision server started.")

        vision_thread = threading.Thread(
            target=vision_loop,
            args=(
                camera,
                detector,
                store,
                cubeeye,
                stop_event,
                calibration,
                display,
            ),
            name="vision",
            daemon=True,
        )

        vision_thread.start()

        print("All systems started.")
        print("Press q in the video window or Ctrl+C to stop.")

        # Keep main alive while the other threads operate
        while not stop_event.is_set():
            time.sleep(0.2)

    except KeyboardInterrupt:
        print("\nShutting down...")

    finally:

        print("Signalling threads to stop...")
        stop_event.set()

        # Stop CubeEye receiver
        cubeeye.stop()

        # Stop vision thread
        if vision_thread is not None:
            vision_thread.join(timeout=3)

        if vision_thread is not None and vision_thread.is_alive():
            print("WARNING: Vision thread still running.")
        else:
            camera.stop()
            print("Normal camera stopped.")

        # Stop TCP server
        if server is not None:
            server.shutdown()
            server.server_close()

        if server_thread is not None:
            server_thread.join(timeout=3)

        if display is not None:
            display.close()

        print("Shutdown complete.")


if __name__ == "__main__":
    main()
