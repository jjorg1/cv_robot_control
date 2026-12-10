# cubeeye_video_receiver.py
Maintains a connection with a CubeEye camera stream from a different computer using [cubeeye_worker.py](../robot_control/cubeeye_worker.md). Uses a separate port from other communication with the robot control computer.

## `decode_point_cloud(raw, width, height)`
Helper function to decode payload from cubeeye_worker.py.

## `CubeEyeVideoReceiver`
Connects with stream from cubeeye_worker.py. Has methods:

### `__init__(self, host, port)`
Configures host and port for communication.

### `start(self)`
Threads receiver process (`run()`), allowing it to run constantly.

### `get_latest_point_cloud(self)`
Retrieves deep copy of latest received and processed point cloud.

### `recv_exact(self, size)`
Takes connection and size of message, reads message chunk by chunk, extending to output variable `data`. Returns `data` in bytes.

### `run(self)`
1. Listens for server
2. When server is found, connects
3. Until stop event (keyboard interrupt),
    * Receives messages with `recv_exact()`
    * Safely unpacks received data
    * Calls `decode_point_cloud()` to process raw data into a CubeEye point cloud
    * Rotates pixel layout of cloud for display
    * Rotates XYZ coordinate system of cloud 180 degrees about z-axis
    * Makes deep copy of point cloud
If the CubeEye client disconnects, waits for reconnection until restored or stop event.

### `stop(self)`
Shuts down socket, closes client, and ends thread.