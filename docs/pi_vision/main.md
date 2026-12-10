# main.py
Contains the main loop and threaded vision loop. Establishes `HOST` and
`PORT` and loads `cubeeye_to_pi_calibration.npz`. Mask-based depth
measurements are implemented in `depth_display.py`; display rendering and
window management are handled by [display.py](./display.md).


## `load_calibration(calibration_file)`
Loads a calibration file (.npz) to adjust depth camera to Picamera.


## `vision_loop(camera, detector, store, cubeeye, stop_event, calibration, display)`
Captures frames, runs inference, measures XYZ values from CubeEye segmentation
masks, and stores results until `stop_event`. `exp.pt` provides segmentation
masks and piece detections. The `display` instance renders the preview.
* `camera`
    * [`Camera()`](./camera.md)
* `detector`
    * [`Detector()`](./detector.md)
* `store`
    * [`DetectionStore()`](./detection_store.md)
* `cubeeye`
    * `CubeEyeVideoReceiver()`
* `stop_event`
    * `threading.Event()`
* `calibration`
    * `dict: {"rvec", "tvec", "camera_matrix", "distortion",}`
        * From `load_calibration()`
* `display`
    * [`VisionDisplay()`](./display.md)




## `main()`
Initializes `Camera()`, `Detector()`, `DetectionStore()`, `threading.Event()`, and `CubeEyeVideoReceiver()`. Starts camera and threads `vision_loop` into `vision_thread` so it can run continuously, while still able to communicate with the connected client computer. Starts [`TCPVisionServer()`](./tcp_server.md). Until a keyboard interrupt, continuously calls `serve_forever()`. On interrupt, stops all processes safely.