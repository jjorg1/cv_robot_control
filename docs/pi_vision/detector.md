# detector.py
Sets up class that operates computer vision model. Has methods:





## `__init__(model_path, confidence)`
Currently, `model_path` defaults to "runs/obb/train-4/weights.best.pt" and `confidence` defaults to 0.5. 





## `detect(frame)`
Uses `frame` as a source to run inference on. Returns `detections`, currently set to `{}` as a placeholder.

!! TODO !!
* Extract detections from result.obb
* Match detection to piece class names
* Return dictionary keyed by piece name
* Ex output structure
```json
{
    "black_pawn": {
        "x": 320.0,
        "y": 210.0,
        "angle": 15.0,
        "confidence": 0.91,
    },
    "white_pawn": None,
}
```
