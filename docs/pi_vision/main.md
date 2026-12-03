# main.py
Contains main loop and threaded vision loop. Establishes `HOST` and `PORT`.
Loads `cubeeye_to_pi_calibration.npz` and projects the live CubeEye point
cloud onto the normal Pi camera preview.




## `vision_loop(camera, detector, store, cubeeye, stop_event, calibration)`
Captures frames, runs inference, overlays the calibrated CubeEye point cloud,
and stores results until `stop_event`. `exp.pt` provides segmentation masks
and piece detections. The live window shows a compact class/confidence label
on each detected object and a sidebar table with confidence and XYZ locations.
The sidebar also shows system CPU usage, total and application RAM, CPU
temperature.
Only projected CubeEye points inside a segmentation mask are drawn.
Masks are not visibly rendered; labels show the class, confidence, and median
mask depth.
* `camera`
    * `Camera()`
* `detector`
    * `Detector()`
* `store`
    * `DetectionStore()`
* `stop_event`
    * `threading.Event()`




## `main()`
Initializes `Camera()`, `Detector()`, `DetectionStore()`, and `threading.Event()`. Starts camera and threads `vision_loop` into `vision_thread` so it can run continuously, while still able to communicate with the connected client computer. Starts `TCPVisionServer()`. Until a keyboard interrupt, continuously calls `serve_forever()`. On interrupt, stops all processes safely.