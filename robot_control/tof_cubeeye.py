
import json
import socket


class ToFCubeEye:
    """PathPilot interface to the separate CubeEye worker process."""

    def __init__(
        self,
        host="127.0.0.1",
        port=5001,
        connect_timeout=3.0,
        request_timeout=3.0,
    ):
        self.host = host
        self.port = port
        self.connect_timeout = connect_timeout
        self.request_timeout = request_timeout

    def get_reading(self):
        """Return the latest CubeEye measurement dictionary.

        Returns:
            dict: x, y, depth, width, height, and timestamp.

        Raises:
            ConnectionError: Worker is unavailable.
            TimeoutError: Worker did not respond in time.
            RuntimeError: Worker returned an error.
            ValueError: Worker returned invalid JSON.
        """
        request = {"type": "get_depth"}

        try:
            with socket.create_connection(
                (self.host, self.port),
                timeout=self.connect_timeout,
            ) as sock:
                sock.settimeout(self.request_timeout)
                sock.sendall(
                    (json.dumps(request) + "\n").encode("utf-8")
                )

                with sock.makefile("r", encoding="utf-8") as reader:
                    response_line = reader.readline()

        except socket.timeout as exc:
            raise TimeoutError(
                "Timed out waiting for CubeEye worker"
            ) from exc
        except OSError as exc:
            raise ConnectionError(
                "Could not connect to CubeEye worker at {}:{}".format(
                    self.host, self.port
                )
            ) from exc

        if not response_line:
            raise ConnectionError(
                "CubeEye worker closed the connection"
            )

        try:
            response = json.loads(response_line)
        except json.JSONDecodeError as exc:
            raise ValueError(
                "CubeEye worker returned invalid JSON"
            ) from exc

        if not response.get("ok"):
            raise RuntimeError(
                response.get("error", "CubeEye request failed")
            )

        data = response.get("data")
        if not isinstance(data, dict):
            raise ValueError("CubeEye response has no valid data")

        data["timestamp"] = response.get("timestamp")
        return data

    def get_depth(self):
        """Return the raw depth value from the latest reading."""
        return self.get_reading()["depth"]

    def is_available(self):
        """Check whether the worker is responding with valid data."""
        try:
            self.get_reading()
            return True
        except (
            ConnectionError,
            TimeoutError,
            RuntimeError,
            ValueError,
        ):
            return False
