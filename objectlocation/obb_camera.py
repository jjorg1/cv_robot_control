from picamera2 import Picamera2
from ultralytics import YOLO
import cv2
import numpy as np

# Load your trained OBB model
model = YOLO("runs/obb/train-4/weights/best.pt")

# Set up camera
picam2 = Picamera2()

config = picam2.create_preview_configuration(
    main={
        "size": (640, 480),
        "format": "RGB888"
    }
)

picam2.configure(config)
picam2.start()

selected_class = None

while True:
    # Capture RGB frame
    frame = picam2.capture_array()

    # Run YOLO OBB inference
    results = model.predict(
        source=frame,
        imgsz=640,
        conf=0.5,
        verbose=False
    )

    result = results[0]

    if selected_class is not None and result.obb is not None:
        obb = result.obb

        corners = obb.xyxyxyxy.cpu().numpy()
        confidences = obb.conf.cpu().numpy()
        class_ids = obb.cls.cpu().numpy().astype(int)

        matching_indices = np.flatnonzero(class_ids == selected_class)
        if matching_indices.size:
            best_index = matching_indices[np.argmax(confidences[matching_indices])]
            box_corners = corners[best_index]
            centroid = box_corners.mean(axis=0)
            edges = np.roll(box_corners, -1, axis=0) - box_corners
            long_side = edges[np.argmax(np.linalg.norm(edges, axis=1))]
            angle = float(np.degrees(np.arctan2(long_side[1], long_side[0])) % 180)
            print(
                f"Class {selected_class} centroid: {centroid.tolist()} "
                f"Long-side angle: {angle:.2f} degrees "
                f"Confidence: {float(confidences[best_index])}"
            )

    # Ultralytics can render the OBB predictions for us
    annotated = results[0].plot()

    # OpenCV expects BGR for display
    annotated = cv2.cvtColor(
        annotated,
        cv2.COLOR_RGB2BGR
    )

    cv2.imshow("YOLO OBB Camera", annotated)

    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    if key in (ord("0"), ord("1")):
        selected_class = int(chr(key))
        print(f"Reporting the highest-confidence detection for class {selected_class}.")

picam2.stop()
cv2.destroyAllWindows()
