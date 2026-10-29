# object_finder.py
Where all the math magic happens. Creates class `ObjectFinder`.

## `ObjectFinder`
Combines Pi vision detections with CubeEye depth readings.

TODO:
* Get robot pose into this
* Joints vs cartesian position

### `__init__(self, vision, tof)`
* `vision`
    * `VisionClient` object
* `tof`
    * `ToFCubeEye` object

### `find_depth(self, pixel_location=None)`
Gets latest CubeEye depth reading from `tof`.

Returns:
```JSON
{
"depth": reading["depth"],
"depth_pixel_x": reading["x"],
"depth_pixel_y": reading["y"],
"timestamp": reading.get("timestamp"),
"source": "cubeeye_center_pixel",
}
```

NOTE:
Current CubeEye worker reports the center pixel. not the supplied `pixel_location`. Temporary values, don't let robot move yet!!!

### `transform_to_robot_coordinates(self, pixel location, depth_reading)`
Placeholder for camera-to-robot coord transformation
        
TODO:
1.  Calibrate cam relative to robot.
2.  Convert vision pixel coordinates and depth into common camera coord system.
3.  Transform camera coordinates into robot coordinates

Returns None for robot coordinates until transform is implemented, preventing placeholder values from being mistaken for valid robot positions.

Returns:
```json
{
    "x": None,
    "y": None,
    "z": None,
    "angle": pixel_location.get("angle"),
    "valid": False,
    "reason": "Camera-to-robot-transformation not implemented",
    "source_pixel_x": pixel_location.get("x"),
    "source_pixel_y": pixel_location.get("y"),
    "source_depth": depth_reading.get("depth"),
}
```

### `find_object(self, piece_name)`
Finds a piece using vision, obtains depth, and prepares result.

Returns None if vision does not detect requested piece. Raises connection or request errors if camera service fails. 

Returns:
```json
{
    "piece": piece_name,
    "vision_location": pixel_location,
    "depth_reading": depth_reading,
    "robot_coordinates": robot_coordinates,
}
```