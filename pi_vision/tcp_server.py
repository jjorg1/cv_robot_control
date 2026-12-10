import socket

from protocol import send_message, recv_message


class TCPVisionServer:
    def __init__(self, host, port, detection_store):
        self.host = host
        self.port = port
        self.detection_store = detection_store
        self.server_socket = None

    def handle_request(self, request):
        request_id = request.get("request_id")
        request_type = request.get("type")

        if request_type == "get_piece_location":
            piece = request.get("piece")

            if not isinstance(piece, str) or not piece:
                return {
                    "type": "error",
                    "request_id": request_id,
                    "error": "Invalid piece name",
                }

            location = self.detection_store.get_piece(piece)

            response = {
                "type": "piece_location",
                "request_id": request_id,
                "piece": piece,
                "found": location is not None,
                "location": location
            }
            print(response)

            return response

        return {
            "type": "error",
            "request_id": request_id,
            "error": "Unknown request type"
        }

    def handle_client(self, client_socket):
        with client_socket:
            while True:
                try:
                    request = recv_message(client_socket)
                    response = self.handle_request(request)
                    send_message(client_socket, response)

                except (ConnectionError, OSError):
                    # Client disconnected or socket failed
                    break

                except (ValueError, UnicodeError):
                    # Invalid framing or payload
                    break

    def serve_forever(self):
        self.server_socket = socket.socket(
            socket.AF_INET, 
            socket.SOCK_STREAM,
        )

        self.server_socket.setsockopt(
            socket.SOL_SOCKET, 
            socket.SO_REUSEADDR, 
            1,
        )

        self.server_socket.bind((self.host, self.port))

        self.server_socket.listen(1)
        print("TCP Vision Server listening on {}:{}".format(self.host, self.port))
        try:
            while True:
                client_socket, address = self.server_socket.accept()
                print(f"Robot connected: {address}")

                self.handle_client(client_socket)

                print("Robot disconnected; waiting for reconnect")

        finally:
            self.close()

    def close(self):
        if self.server_socket is not None:
            self.server_socket.close()
            self.server_socket = None