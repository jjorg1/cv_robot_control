import ctypes
import json
import socket
import socketserver
import threading
import time
import struct
import zlib

import CubeEye as cu
import numpy as np



HOST = "127.0.0.1"
PORT = 5001

depth_lock = threading.Lock()
latest_depth = None
latest_depth_time = None

video_lock = threading.Lock()

latest_point_cloud = None
video_frame_id = 0

PI_HOST = "192.168.50.1"
VIDEO_PORT = 5002


class CubeEyeSink(cu.Sink):
    """Receives CubeEye point clouds and stores the latest center depth."""

    def __init__(self):
        super().__init__()

    def name(self):
        return "CubeEyeWorkerSink"

    def onCubeEyeCameraState(self, name, serial_number, uri, state):
        print("Camera state:", name, state, flush=True)

    def onCubeEyeCameraError(self, name, serial_number, uri, error):
        print("Camera error:", name, error, flush=True)

    def onCubeEyeFrameList(self, name, serial_number, uri, frames):
        global latest_depth, latest_depth_time
        global latest_point_cloud, video_frame_id

        if frames is None:
            return

        for frame in frames:
            if frame.frameType() != cu.FrameType_PointCloud:
                continue

            if frame.dataType() != cu.DataType_F32:
                continue

            point_cloud_frame = cu.frame_cast_pcl32f(frame)

            width = point_cloud_frame.width()
            height = point_cloud_frame.height()

            if width <= 0 or height <= 0:
                continue

            point_count = width * height
            x_size = point_cloud_frame.dataXsize()
            y_size = point_cloud_frame.dataYsize()
            z_size = point_cloud_frame.dataZsize()
            if (
                x_size != point_count
                or y_size != point_count
                or z_size != point_count
            ):
                continue

            x_ptr = (ctypes.c_float * x_size).from_address(
                int(point_cloud_frame.dataXptr())
            )
            y_ptr = (ctypes.c_float * y_size).from_address(
                int(point_cloud_frame.dataYptr())
            )
            z_ptr = (ctypes.c_float * z_size).from_address(
                int(point_cloud_frame.dataZptr())
            )

            x_values = np.ctypeslib.as_array(x_ptr).copy()
            y_values = np.ctypeslib.as_array(y_ptr).copy()
            z_values = np.ctypeslib.as_array(z_ptr).copy()
            point_cloud = np.stack(
                (x_values, y_values, z_values),
                axis=-1,
            ).reshape((height, width, 3))

            # print("Point cloud shape:", point_cloud.shape)

            # for name, values in (
            #     ("X", x_values),
            #     ("Y", y_values),
            #     ("Z", z_values),
            # ):
            #     finite = values[np.isfinite(values)]

            #     print(
            #         "{}: min={}, max={}, nonzero={}, finite={}".format(
            #             name,
            #             np.min(finite) if finite.size else None,
            #             np.max(finite) if finite.size else None,
            #             np.count_nonzero(finite),
            #             finite.size
            #         ),
            #         flush=True
            #     )

            # print("First 20 Z values:", z_values[:20], flush=True)
            # print(
            #     "Center XYZ:",
            #     point_cloud[height // 2, width // 2],
            #     flush=True
            # )

            # Center pixel in row-major image layout.
            center_x = width // 2
            center_y = height // 2
            depth_value = float(point_cloud[center_y, center_x, 2])

            # Update measurement and point-cloud buffers.
            with depth_lock:
                latest_depth = {
                    "x": center_x,
                    "y": center_y,
                    "depth": depth_value,
                    "width": width,
                    "height": height,
                }
                latest_depth_time = time.time()

            with video_lock:
                latest_point_cloud = point_cloud
                video_frame_id += 1

class CubeEyeVideoStreamer:
    """Streams the latest CubeEye XYZ point cloud to the Pi."""

    def __init__(self, host, port=5002):
        self.host = host
        self.port = port

        self.stop_event = threading.Event()
        self.thread = None

    def start(self):
        self.thread = threading.Thread(
            target=self.run,
            name="CubeEyeVideoStreamer",
            daemon=True,
        )
        self.thread.start()

    def run(self):

        last_frame_id = -1
        sock = None

        while not self.stop_event.is_set():
            try:
                # Connect to the Pi when necessary
                if sock is None:
                    sock = socket.create_connection(
                        (self.host, self.port), 
                        timeout=2.0
                    )
                    sock.settimeout(2.0)

                    print(f"Pi video connection established", flush=True)

                valid = (
                    np.isfinite(point_cloud).all(axis=2)
                    & (point_cloud[:, :, 2] > 0)
                )

                print(
                    "Valid depth pixels: {} / {}".format(
                        np.count_nonzero(valid),
                        width * height
                    ),
                    flush=True
                )

                # Get the latest point cloud.
                with video_lock:
                    point_cloud = latest_point_cloud
                    frame_id = video_frame_id

                

                if point_cloud is None or frame_id == last_frame_id:
                    self.stop_event.wait(0.01)
                    continue

                point_cloud = point_cloud.copy()

                # The payload is row-major XYZ float32 triples in network byte order.
                payload = point_cloud.astype(">f4", copy=False).tobytes()
                compressed = zlib.compress(payload, level=1)

                height, width, _ = point_cloud.shape

                # Header: width, height, compressed point-cloud data length.
                header = struct.pack(
                    "!III",
                    width,
                    height,
                    len(compressed)
                )

                sock.sendall(header + compressed)

                last_frame_id = frame_id

            except (OSError, ConnectionError) as exc:

                print(f"Pi video connection error: {exc}", flush=True)

                if sock is not None:
                    try:
                        sock.close()
                    except OSError:
                        pass

                sock = None
                self.stop_event.wait(2.0)

        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass

    def stop(self):
        self.stop_event.set()

        if self.thread is not None:
            self.thread.join(timeout=3.0)

class RequestHandler(socketserver.StreamRequestHandler):
    """Handles one JSON request per line."""

    def handle(self):
        for raw_line in self.rfile:
            try:
                request = json.loads(raw_line.decode("utf-8"))

                if request.get("type") != "get_depth":
                    response = {
                        "ok": False,
                        "error": "Unknown request type",
                    }
                else:
                    with depth_lock:
                        depth = latest_depth
                        timestamp = latest_depth_time

                    if depth is None:
                        response = {
                            "ok": False,
                            "error": "No depth frame received yet",
                        }
                    else:
                        response = {
                            "ok": True,
                            "timestamp": timestamp,
                            "data": depth,
                        }

            except (json.JSONDecodeError, UnicodeDecodeError):
                response = {
                    "ok": False,
                    "error": "Invalid JSON request",
                }

            self.wfile.write(
                (json.dumps(response) + "\n").encode("utf-8")
            )
            self.wfile.flush()


class LocalTCPServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True


def main():
    camera = None
    server = None
    sink = None
    streamer = None

    try:
        print("Searching for CubeEye camera...", flush=True)
        sources = cu.search_camera_source()

        if sources is None or sources.size() == 0:
            raise RuntimeError("No CubeEye camera found")

        print("Available cameras:", sources.size(), flush=True)

        camera = cu.create_camera(sources[0])
        if camera is None:
            raise RuntimeError("Could not create CubeEye camera")

        sink = CubeEyeSink()
        camera.addSink(sink)

        result = camera.prepare()
        if result != cu.Result_Success:
            raise RuntimeError(
                "Camera prepare failed: " + str(result)
            )

        print("Starting point-cloud streaming...", flush=True)

        result = camera.run(cu.FrameType_PointCloud)
        if result != cu.Result_Success:
            raise RuntimeError(
                "Camera run failed: " + str(result)
            )

        streamer = CubeEyeVideoStreamer(
            PI_HOST, 
            VIDEO_PORT,
        )

        streamer.start()

        server = LocalTCPServer((HOST, PORT), RequestHandler)

        server_thread = threading.Thread(
            target=server.serve_forever,
            daemon=True,
        )
        server_thread.start()

        print(
            "CubeEye worker ready on {}:{}".format(HOST, PORT),
            flush=True,
        )
        print("Press Ctrl+C to stop.", flush=True)

        while True:
            time.sleep(1)

    except KeyboardInterrupt:
        print("\nStopping CubeEye worker...", flush=True)

    finally:
        if server is not None:
            server.shutdown()
            server.server_close()

        if streamer is not None:
            streamer.stop()

        if camera is not None:
            try:
                camera.stop()
            except Exception as exc:
                print("Camera stop warning:", exc, flush=True)

            try:
                cu.destroy_camera(camera)
            except Exception as exc:
                print("Camera cleanup warning:", exc, flush=True)

        print("CubeEye worker stopped.", flush=True)


if __name__ == "__main__":
    main()
