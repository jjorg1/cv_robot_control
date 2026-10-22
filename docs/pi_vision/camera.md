# camera.py
Outlines a class `Camera` with methods:

### `__init__(size)`

* Allows camera to be set with different size configurations.

* Omitting size defaults to 680x480.

### `start()`

* Configures camera with configuration set in `__init__`.

* Starts camera.

### `capture_frame()`

* If camera has been started, returns 2D image from camera.

### `stop()`

* Stops camera.