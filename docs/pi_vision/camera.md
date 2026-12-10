# camera.py
Outlines a class `Camera` and helper function `crop_frame()`.

#### `crop_frame(frame, center_x, center_y, crop_width, crop_height)`
Simply crops and recenters frame.


## `Camera`
Configures and controls Picamera. Has methods:

#### `__init__(self, size, exposure_time, analogue_gain)`
* Allows configuration of size, exposure, and gain.
* Omitting size defaults to 680x480.
* Omitting exposure time defaults to 15000.
* Omitting analogue gain defaults to 2.0.

#### `start()`
* Configures camera with configuration set in `__init__`.

* Starts camera.

#### `capture_frame()`

* If camera has been started, returns 2D image from camera cropped by `crop_frame()`.

#### `stop()`

* Stops camera.