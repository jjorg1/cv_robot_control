import socket
import struct
import zlib
import threading

import numpy as np


def decode_point_cloud(raw, width, height):
    """Decode row-major XYZ float32 triples from the worker payload."""
    expected_size = width * height * 3 * np.dtype(">f4").itemsize
    if len(raw) != expected_size:
        raise ValueError("Invalid point-cloud frame size")

    return np.frombuffer(raw, dtype=">f4").astype(np.float32).reshape(
        (height, width, 3)
    )


R = np.array([
    [-1, 0, 0],
    [ 0,-1, 0],
    [ 0, 0, 1]
], dtype=np.float32)


class CubeEyeVideoReceiver:

    def __init__(self, host="0.0.0.0", port=5002):

        self.host = host
        self.port = port

        self.latest_point_cloud = None
        self.frame_lock = threading.Lock()

        self.stop_event = threading.Event()
        self.thread = None

        self.server = None
        self.client = None

    def start(self):
        self.thread = threading.Thread(
            target=self.run,
            name="cubeeye-video",
            daemon=True,
        )

        self.thread.start()

    def get_latest_point_cloud(self):

        with self.frame_lock:
            if self.latest_point_cloud is None:
                return None

            return self.latest_point_cloud.copy()

    def recv_exact(self, size):

        data = bytearray()

        while len(data) < size:

            if self.stop_event.is_set():
                return None

            try:
                chunk = self.client.recv(size - len(data))

            except socket.timeout:
                continue

            if not chunk:
                raise ConnectionError("Tormach Disconnected")

            data.extend(chunk)

        return bytes(data)

    def run(self):

        self.server = socket.socket(
            socket.AF_INET, 
            socket.SOCK_STREAM,
        )

        self.server.setsockopt(
            socket.SOL_SOCKET, 
            socket.SO_REUSEADDR, 
            1,
        )

        self.server.bind((self.host, self.port))
        self.server.listen(1)
        self.server.settimeout(0.5)

        print("CubeEye video receiver listening on port", self.port)

        try:

            while not self.stop_event.is_set():

                try:
                    self.client, address = self.server.accept()
    

                except socket.timeout:
                    continue

                print("CubeEye connected:", address)

                self.client.settimeout(0.5)

                try:

                    while not self.stop_event.is_set():

                        header = self.recv_exact(12)

                        if header is None:
                            break

                        width, height, data_size = struct.unpack(
                            "!III", header
                        )

                        if (
                            width <= 0 or height <= 0
                            or width > 4096 or height > 4096
                            or data_size <= 0 
                            or data_size > 20_000_000
                        ):
                            raise ValueError("Invalid frame header")

                        compressed = self.recv_exact(data_size)

                        if compressed is None:
                            break

                        raw = zlib.decompress(compressed)

                        point_cloud = decode_point_cloud(raw, width, height)

                        # Rotate the pixel layout 180 degrees
                        rotated_cloud = np.rot90(point_cloud, 2)

                        # Rotate the XYZ coordinate system 180 degrees around Z
                        rotated_cloud = rotated_cloud @ R.T

                        with self.frame_lock:
                            self.latest_point_cloud = rotated_cloud.copy()

                except (OSError, ValueError, zlib.error) as exc:
                    print("CubeEye video connection error:", exc)

                finally:
                    if self.client is not None:
                        self.client.close()
                        self.client = None

                    print("CubeEye video client disconnected, waiting for reconnection...")

        finally:

            if self.server is not None:
                self.server.close()
                self.server = None


    def stop(self):

        self.stop_event.set()

        if self.client is not None:
            try:
                self.client.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

            try:
                self.client.close()
            except OSError:
                pass

        if self.thread is not None:
            self.thread.join(timeout=3.0)   

