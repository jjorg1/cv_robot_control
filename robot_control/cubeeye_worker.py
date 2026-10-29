import ctypes
import json
import socketserver
import threading
import time

import CubeEye as cu
import numpy as np


HOST = "127.0.0.1"
PORT = 5001

depth_lock = threading.Lock()
latest_depth = None
latest_depth_time = None


class CubeEyeSink(cu.Sink):
    """Receives CubeEye frames and stores the latest center depth."""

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

        if frames is None:
            return

        for frame in frames:
            if not frame.isBasicFrame():
                continue

            if frame.dataType() != cu.DataType_U16:
                continue

            if frame.frameType() != cu.FrameType_Depth:
                continue

            depth_frame = cu.frame_cast_basic16u(frame)

            width = depth_frame.width()
            height = depth_frame.height()

            if width <= 0 or height <= 0:
                continue

            # Center pixel in row-major image layout.
            center_x = width // 2
            center_y = height // 2
            position = center_y * width + center_x

            data_ptr = ctypes.c_uint16 * depth_frame.dataSize()
            data_ptr = data_ptr.from_address(
                int(depth_frame.dataPtr())
            )
            data_array = np.ctypeslib.as_array(data_ptr)

            if position >= len(data_array):
                continue

            depth_value = int(data_array[position])

            with depth_lock:
                latest_depth = {
                    "x": center_x,
                    "y": center_y,
                    "depth": depth_value,
                    "width": width,
                    "height": height,
                }
                latest_depth_time = time.time()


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

        print("Starting depth streaming...", flush=True)

        result = camera.run(cu.FrameType_Depth)
        if result != cu.Result_Success:
            raise RuntimeError(
                "Camera run failed: " + str(result)
            )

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
