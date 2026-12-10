# segmentation_mask_viewer.py

Run `python -m pi_vision.segmentation_mask_viewer` to show the live Pi-camera
feed with white outlines around each detected segmentation mask and a
class/confidence label on each piece. This viewer uses the camera and detector
only; it does not start the CubeEye receiver or display depth/point-cloud data.
Press `q` or Escape to stop the viewer.
