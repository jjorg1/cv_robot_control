from ultralytics import YOLO
import numpy as np
import cv2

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

        best_by_class = {
            name: None for name in result.names.values()
        }

        if result.obb is None or len(result.obb) == 0:
            return best_by_class, frame

        obb = result.obb
        corners = obb.xyxyxyxy.cpu().numpy()
        confidences = obb.conf.cpu().numpy()
        classes = obb.cls.cpu().numpy().astype(int)
        angles = obb.xywhr[:, 4].cpu().numpy()


        for i, class_id in enumerate(classes):
            class_name = result.names[class_id]
            confidence = float(confidences[i])

            current = best_by_class[class_name]

            if (current is None or confidence > current["confidence"]):
                points = corners[i].reshape(4,2)

                best_by_class[class_name] = {
                    "corners": points.astype(np.float32),
                    "x": float(points[:, 0].mean()),
                    "y": float(points[:, 1].mean()),
                    "angle": float(np.degrees(angles[i])),
                    "confidence": confidence,
                }

        preview = frame.copy()

        for class_name, detection in best_by_class.items():
            if detection is None:
                continue

            for i, class_id in enumerate(classes):
                if (
                    result.names[class_id] == class_name
                    and float(confidences[i]) == detection["confidence"]
                ):
                    points = corners[i].reshape(4, 2).astype(np.int32)

                    cv2.polylines(
                        preview, [points], True, (0, 255, 0), 2
                    )

                    cv2.putText(
                        preview,
                        f"{class_name} {detection['confidence']:.2f}",
                        tuple(points[0]),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 255, 0),
                        2,
                    )
                    break

        return best_by_class, preview
