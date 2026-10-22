# main.py
Contains main loop and threaded vision loop. Establishes `HOST` and `PORT`.




## `vision_loop(camera, detector, store, stop_event)`
Captures frames, runs inference, and stores results, until `stop_event`.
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