from ultralytics import YOLO

class Detector:
    def __init__(
        self,
        model_path="runs/obb/train-4/weights/best.pt",
        confidence=0.5,
    ):
        self.model = YOLO(model_path)
        self.confidence = confidence

    def detect(self, frame):
        results = self.model.predict(
            source = frame,
            imgsz=640,
            conf=self.confidence,
            verbose=False,
        )

        result = results[0]

        # TODO: Extract detections from result.obb.
        # Match each detection to your chess-piece class names.
        # Return a dictionary keyed by piece name.
        #
        # Example output structure:
        # {
        #     "black_pawn": {
        #         "x": 320.0,
        #         "y": 210.0,
        #         "angle": 15.0,
        #         "confidence": 0.91,
        #     },
        #     "white_pawn": None,
        # }

        detections = {}

        return detections