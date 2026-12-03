from ultralytics import YOLO
import numpy as np
import cv2
from pathlib import Path

class Detector:
    def __init__(
        self,
        model_path=None,
        confidence=0.5,
    ):
        if model_path is None:
            model_path = Path(__file__).resolve().with_name("exp.pt")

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
        height, width = frame.shape[:2]

        detections = {
            name: None for name in result.names.values()
        }
        class_masks = {}

        if result.masks is None or len(result.masks) == 0:
            return detections, class_masks

        confidences = result.boxes.conf.cpu().numpy()
        classes = result.boxes.cls.cpu().numpy().astype(int)

        for i, class_id in enumerate(classes):
            class_name = result.names[class_id]
            confidence = float(confidences[i])

            points = np.rint(result.masks.xy[i]).astype(np.int32)
            mask = np.zeros((height, width), dtype=np.uint8)

            if len(points) >= 3:
                cv2.fillPoly(mask, [points], 255)

            ys, xs = np.nonzero(mask)
            if len(xs) == 0:
                continue

            current = detections[class_name]
            if current is not None and confidence <= current["confidence"]:
                continue

            detections[class_name] = {
                "x": float(np.mean(xs)),
                "y": float(np.mean(ys)),
                "confidence": confidence,
                "angle": 0.0,
            }
            class_masks[class_name] = mask.astype(bool)

        return detections, class_masks
