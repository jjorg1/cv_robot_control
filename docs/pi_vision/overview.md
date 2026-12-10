# pi_vision
Contains Raspberry Pi side systems for hosting a TCP server, running a camera, performing inference on input images, and sending appropriate data via TCP. 

Headless operation is possible, though with an AI-driven robotic arm, it is important to have a good monitoring system to avoid crashes and check the computer vision model's work.

Use the [point-cloud viewer](./point_cloud_viewer.md) to inspect CubeEye points and hover for calibrated measurements.

Use the [segmentation-mask viewer](./segmentation_mask_viewer.md) to inspect live mask boundaries and per-piece class/confidence labels without CubeEye depth data.
