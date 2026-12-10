# display.py
Contains the Pi vision rendering helpers and `VisionDisplay`, which manages the
live preview window. It overlays masked CubeEye points and detection labels,
shows detected-piece and system-usage tables, and renders depth measurement
visualizations.

`VisionDisplay.show()` displays each composed preview and reports whether the
user pressed `q`. `VisionDisplay.close()` releases OpenCV windows.


## `SystemMonitor`
Reads Linux system and processes resource metrics. This allows continuous monitoring of hardware usage.

## `draw_detections(frame, detections)`
Draws a class and confidence tag above each masked point cloud.

## `draw_piece_table(frame, detections, system_metrics, panel_width)`
Creates a sidebar that lists locations of each piece relative to the camera, as well as system resource usage from `SystemMonitor`.

## `overlay_point_cloud(frame, point_cloud, calibration, segmentation_masks, point_step)`
Using a segmentation mask generated from [detector.py](./detector.md), projects only points within that mask. This only affects the display.
1. Checks for mask, if None, return original frame.
2. Uses an index mask to filter `point_cloud`.
3. Checks for depths within cloud being valid.
4. Normalizes between 10th and 90th percentiles.
5. Colorizes and returns an overlaid frame.

## `VisionDisplay`
Maintains monitor window with methods:
### `__init__(self)`
Starts `SystemMonitor`.
### `open(self)`
Creates cv2 window.
### `show(self, frame, detections, point_cloud, calibration, segmentation_masks)`
1. Collects system metrics from `SystemMonitor`.
2. Calls `overlay_point_cloud()` to get `preview`.
3. Passes `preview` into `draw_detections()` to add object tags.
4. Calls `draw_piece_table()` to obtain table.
5. Combines and displays.
### `close()`
On stop event (keyboard interrupt), destroys windows.


