# vision_client.py
Defines class `VisionClient` with attributes:
* `self.tcp`
* `self.next_request_id`

## `__init__(tcp_client)`
Sets `self.tcp` to `tcp_client`, a `TCPClient` object.

## `get_piece_location(piece_name)`
Takes the name of a chess piece and returns the location. Sets `request_id` to incrementing numbers. Establishes `get_piece_location` request format:
```json
request = {
    "type": "get_piece_location",
    "piece": piece_name,
    "request_id": request_id,
}
```
Calls `request(request)` for handling by the `TCPClient`. The format of the returned `location` has not been set, likely to be similar to:
```
{
    "x": 320.0,
    "y": 210.0,
    "angle": 15.0,
    "confidence": 0.91,
}
```