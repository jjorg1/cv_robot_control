# point_cloud_viewer.py

Run `python -m pi_vision.point_cloud_viewer` to start the interactive CubeEye
point-cloud viewer. It listens through `CubeEyeVideoReceiver` on `HOST` and
`PORT` (defaults: `0.0.0.0:5002`), and loads
`cubeeye_to_pi_calibration.npz` from the repository root.
Stop `pi_vision.main` before starting the viewer unless you change its `PORT`,
because both receivers cannot bind to the same port.

The OpenCV window displays the CubeEye grid colored by depth. Click a point to
see its grid pixel, raw XYZ, the corrected XYZ returned by
`measure_mask_depths`, and its calibrated Pi-camera pixel projection. Press
`q` or Escape to stop the receiver.
