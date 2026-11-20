import threading
import time
import cv2
import numpy as np

from camera import Camera
from detector import Detector
from detection_store import DetectionStore
from tcp_server import TCPVisionServer

from cubeeye_video_receiver import CubeEyeVideoReceiver
from depth_display import (
    colorize_depth,
    draw_measurement_areas,
    measure_detection_depths,
)


HOST = "192.168.50.1"
PORT = 5000


def vision_loop(camera, detector, store, cubeeye, stop_event):

    while not stop_event.is_set():

        # Normal camera image
        frame = camera.capture_frame()

        # Run existing YOLO detection and get annotated preview
        detections, preview = detector.detect(frame)

        # Get newest CubeEye point cloud without blocking.
        point_cloud = cubeeye.get_latest_point_cloud()

        detections, measurement_areas = measure_detection_depths(
            detections,
            point_cloud,
            frame.shape[:2],
        )

        depth = None if point_cloud is None else point_cloud[:, :, 2]
        
        store.update(detections)
        print(detections)

        height, width = preview.shape[:2]

        if depth is not None:

            depth_preview = colorize_depth(depth)

            # Match CubeEye image to normal camera dimensions
            depth_preview = cv2.resize(
                depth_preview,
                (width, height),
            )


        else:

            # Placeholder while waiting for CubeEye connection
            height, width = preview.shape[:2]

            depth_preview = np.zeros(
                (height, width, 3),
                dtype=np.uint8,
            )

            cv2.putText(
                depth_preview,
                "Waiting for CubeEye connection...",
                (20, height // 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
            )

        cv2.line(preview, (0, 0), (width, height), (0, 0, 255), 2)
        cv2.line(preview, (width, 0), (0, height), (0, 0, 255), 2)
        cv2.line(depth_preview, (0, 0), (width, height), (0, 0, 255), 2)
        cv2.line(depth_preview, (width, 0), (0, height), (0, 0, 255), 2)

        if depth is not None:
            draw_measurement_areas(
                depth_preview,
                detections,
                measurement_areas,
                depth.shape,
            )

        # Add labels
        cv2.putText(
            preview,
            "Normal Camera",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2,
        )

        cv2.putText(
            depth_preview,
            "CubeEye Depth",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
        )



        # Combine the two feeds
        combined = cv2.hconcat([
            preview,
            depth_preview,
        ])



        cv2.imshow(
            "Robot Vision Monitoring",
            combined
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            stop_event.set()
            break


def main():

    camera = Camera()
    detector = Detector()
    store = DetectionStore()

    stop_event = threading.Event()

    cubeeye = CubeEyeVideoReceiver(
        host="0.0.0.0",
        port=5002,
    )

    server = None
    vision_thread = None
    server_thread = None

    try:

        print("Starting normal camera...")
        camera.start()

        print("Starting CubeEye video receiver...")
        cubeeye.start()

        print("Starting vision server...")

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

        cv2.destroyAllWindows()

        print("Shutdown complete.")


if __name__ == "__main__":
    main()
