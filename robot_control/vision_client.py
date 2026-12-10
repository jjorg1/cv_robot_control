class VisionClient:
    def __init__(self, tcp_client):
        self.tcp = tcp_client
        self.next_request_id = 1

    def get_piece_location(self, piece_name):
        request_id = self.next_request_id
        self.next_request_id += 1

        request = {
            "type": "get_piece_location",
            "piece": piece_name,
            "request_id": request_id,
        }

        response = self.tcp.request(request)

        if response.get("request_id") != request_id:
            raise RuntimeError("Mismatched vision response")

        if response.get("type") == "error":
            raise RuntimeError(
                f"Vision server error: {response.get('error')}"
            )

        if response.get("type") != "piece_location":
            raise RuntimeError("Unexpected vision response")

        if response.get("piece") != piece_name:
            raise RuntimeError("Response contains wrong piece")

        if not response.get("found"):
            return None

        location = response.get("location")

        if not isinstance(location, dict):
            raise RuntimeError("Invalid location format")

        return location["xyzabc"]
    