# cubeeye_worker.py

Unlike the rest of the robot_control files, this lives in the /release folder of the control computer. It is run on its own before anything else. It continues to run in the background, and communicates with the main robot_control via localhost. It sends row-major XYZ float32 point clouds to the Pi over port 5002, and exposes the center point's Z value over localhost. Establishes classes `CubeEyeSink`, `CubeEyeVideoStreamer`, `RequestHandler`, and `LocalTCPServer`.

## Global variables
* `latest_depth`
    * `{"x": center_x, "y": center_y, "depth": center_z, "width": width, "height": height}`
* `latest_depth_time`
    * float
* `latest_point_cloud`
    * `(height, width, 3)` array of XYZ float32 values
    


## `CubeEyeSink`
Receives CubeEye point-cloud frames and stores the latest point cloud. It also updates the center depth returned by `RequestHandler` from the center point's Z coordinate.

### `onCubeEyeFrameList(self, name, serial_number, uri, frames)`
Updates global variables `latest_depth` and `latest_depth_time`. Currently, only uses `self` and `frames`. 
* `frames`
    * Uses frames of `DataType_F32` and `FrameType_PointCloud` as defined by CubeEye.
    * The X, Y, and Z buffers are combined into row-major XYZ triples for transmission.

## `CubeEyeVideoStreamer`
Compresses each new point cloud and sends it to the Pi. The 12-byte header contains network-order width, height, and compressed payload length. The payload is zlib-compressed XYZ float32 triples in network byte order.

## `RequestHandler`
Handles one JSON request per line.

### `handle(self)`
Sends JSON message

## `LocalTCPServer`
Configures server.

## `main()`
1. Looks for CubeEye camera.
2. Creates camera object.
3. Creates `CubeEyeSink` object, adding it to camera.
4. Starts the camera's point-cloud stream and Pi streamer.
5. Creates server, makes a thread from it, and starts the thread.
6. Waits for keyboard interrupt to stop.
7. Shuts down server and closes it.
8. Stops camera and destroys it.