# tof_cubeeye.py
Creates class `ToFCubeEye`, which allows PathPilot to interface with the worker created in cubeeye_worker.py.

## `ToFCubeEye`
Contains functions

### `__init__(self, host, port, connect_timeout, request_timeout)`
Creates the `ToFCubeEye` object. `host` and `port` should be matched to whatever the cubeeye_worker is communicating over, likely localhost.

### `get_reading(self)`
Returns Latest CubeEye measurement dictionary:
* dict: x, y, depth, width, height, and timestamp.

Raises:
* ConnectionError: Worker is unavailable.
* TimeoutError: Worker did not respond in time.
* RuntimeError: Worker returned an error.
* ValueError: Worker returned invalid JSON.

This function actually creates the connection, waiting until `connect_timeout` to give up. Requests dictionary from cubeeye_worker, waiting until `request_timeout` to give up. If it works, returns the appropriate dictionary.

### `get_depth(self)`
Returns raw depth from latest reading by calling `get_reading`.

### `is_available(self)`
Checks if worker is responding with valid data.
