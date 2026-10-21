import socket

from protocol import send_message, recv_message


class TCPClient:
    def __init__(
        self,
        host,
        port,
        connect_timeout=5.0,
        request_timeout=3.0,
    ):
        self.host = host
        self.port = port
        self.connect_timeout = connect_timeout
        self.request_timeout = request_timeout
        self.sock = None

    def connect(self):
        if self.sock is not None:
            return

        sock = socket.create_connection(
            (self.host, self.port),
            timeout=self.connect_timeout
        )
        sock.settimeout(self.request_timeout)
        self.sock = sock

    def request(self, message):
        if self.sock is None:
            raise ConnectionError("Not connected to Pi")

        try:
            send_message(self.sock, message)
            return recv_message(self.sock)

        except (OSError, ValueError):
            self.close
            raise

    def close(self):
        if self.sock is not None:
            try:
                self.sock.close()
            finally:
                self.sock = None