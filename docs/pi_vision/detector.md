# detector.py
Sets up class that uses a segmentation model to perform inference on incoming frames.


## `Detector`
Runs inference. Has attributes:
* `model`
    * YOLO model
* `confidence`
    * float
        * Minimum confidence required to classify an object
Has methods:
### `__init__(self, model_path, confidence)`
Loads model.
### `detect(self, frame)`
Uses model to make predictions, returning all detected instances so location
selection can happen after CubeEye coordinates and configured offsets are
applied. Returns:
* `detections`
    * `dict: {class_name: [{"x", "y", "confidence", "angle"}, ...]}`
* `class_masks`
    * `dict: {class_name: [mask, ...]}`
        * Each boolean mask corresponds to the detection at the same index.
