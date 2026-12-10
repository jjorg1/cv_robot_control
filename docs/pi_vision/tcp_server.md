# tcp_server.py
Outlines a class `TCPVisionServer` to manage communication with robot control computer. Allows controller to make requests for object locations.


## `TCPVisionServer`
Manages communication with connected computer. Has methods:

### `__init__(self, host, port, detection_store)`
* `host`
    * Address of connected computer
* `port`
    * Desired port of connected computer
* `detection_store`
    * Managed by [detection_store.py](./detection_store.md)

### `handle_request(request)`
Takes `request` and returns `response`, outlined below. First, determines the type of request being made.
*  `request` - JSON string containing a minimum of two items:
    * `request_id`
        * `int`
        * Ensures messages are not mixed up when sent in rapid succession.
        * Set up on robot side in [vision_client.py](../robot_control/vision_client.md).
    * `type`
        * `string`
        * Allows for different things to be asked for from the vision system.
        * Currently, only allowed type is `"get_piece_location"`.

#### `type: get_piece_location`
Requires `piece` to be specified in request. Fetches most recent location of a specific piece, returns output message

```json
{
    "type": "piece_location",
    "request_id": request_id,
    "piece": piece,
    "found": location is not None,
    "location": location
}
```

#### Other request type:
Returns error message

```json
{
    "type": "error",
    "request_id": request_id,
    "error": "Unknown request type"
}
```





### `handle_client(client_socket)`

Until link with `client_socket` is broken, calls [`recv_message(client_socket)`](./protocol.md), `handle_request(request)`, and [`send_message(client_socket, response)`](./protocol.md). Functionally, waits for requests, puts together a response, and sends the response.





### `serve_forever()`
Sets up socket for communication. Binds to `host` and `port`. When client is connected, calls `handle_client(client_socket)`.





### `close()`
Closes socket