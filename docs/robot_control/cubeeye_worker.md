# cubeeye_worker.py

Unlike the rest of the robot_control files, this lives in the /release folder of the control computer. It is run on its own before anything else. It continues to run in the background, and communicates with the main robot_control via localhost. Establishes classes `CubeEyeSink`, `RequestHandler`, and `LocalTCPServer`.

## Global variables
* `latest_depth`
    * `{"x": center_x, "y": center_y, "depth": depth_value, "width": width, "height": height}`
* `latest_depth_time`
    * float
    


## `CubeEyeSink`
At the moment, receives CubeEye frames and stores the latest center depth. When called from robot_control, it sends over the latest center depth. Next, it will need to return a matrix of depths over a specified range.

### `onCubeEyeFrameList(self, name, serial_number, uri, frames)`
Updates global variables `latest_depth` and `latest_depth_time`. Currently, only uses `self` and `frames`. 
* `frames`
    * Must be a `BasicFrame`, `DataType_U16`, and `FrameType_Depth` as defined by CubeEye.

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
4. Starts camera stream.
5. Creates server, makes a thread from it, and starts the thread.
6. Waits for keyboard interrupt to stop.
7. Shuts down server and closes it.
8. Stops camera and destroys it.