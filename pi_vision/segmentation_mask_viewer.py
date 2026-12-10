import cv2
import numpy as np

from camera import Camera
from detector import Detector


WINDOW_NAME = "Segmentation masks"


def draw_segmentation_masks(frame, detections, segmentation_masks):
    """Draw white instance boundaries and class/confidence labels."""
    preview = frame.copy()
    height, width = frame.shape[:2]
    line_thickness = max(1, round(min(height, width) / 240))
    font_scale = max(0.25, min(0.45, height / 640 * 0.75))
    font = cv2.FONT_HERSHEY_SIMPLEX
    label_gap = 4
    labels = []
    top_padding = 0

    for class_name, class_masks in segmentation_masks.items():
        if class_masks is None:
            continue

        masks = class_masks if isinstance(class_masks, list) else [class_masks]
        class_detections = detections.get(class_name, [])
        instances = (
            class_detections
            if isinstance(class_detections, list)
            else [class_detections]
        )
        if len(instances) != len(masks):
            raise ValueError(
                f"Detection and mask counts differ for {class_name}"
            )

        best_index = max(
            (
                index
                for index, detection in enumerate(instances)
                if detection is not None
            ),
            key=lambda index: instances[index]["confidence"],
            default=None,
        )
        if best_index is None:
            continue

        detection = instances[best_index]
        mask = masks[best_index]
        if mask.shape != (height, width):
            mask = cv2.resize(
                mask.astype(np.uint8),
                (width, height),
                interpolation=cv2.INTER_NEAREST,
            )
        binary_mask = (mask > 0).astype(np.uint8)
        contours, _ = cv2.findContours(
            binary_mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )
        if not contours:
            continue

        cv2.drawContours(
            preview,
            contours,
            -1,
            (255, 255, 255),
            line_thickness,
            cv2.LINE_AA,
        )

        moments = cv2.moments(binary_mask)
        if moments["m00"] == 0:
            continue
        center_x = round(moments["m10"] / moments["m00"])
        top_y = int(np.flatnonzero(np.any(binary_mask, axis=1))[0])
        label = f"{class_name} {detection['confidence']:.0%}"
        (text_width, text_height), _ = cv2.getTextSize(
            label,
            font,
            font_scale,
            1,
        )
        label_x = min(
            max(0, center_x - text_width // 2),
            max(0, width - text_width - 1),
        )
        labels.append((label, label_x, top_y - label_gap))
        top_padding = max(
            top_padding,
            text_height + label_gap - top_y,
        )

    if top_padding:
        preview = cv2.copyMakeBorder(
            preview,
            top_padding,
            0,
            0,
            0,
            cv2.BORDER_CONSTANT,
            value=(0, 0, 0),
        )

    for label, label_x, label_y in labels:
        label_y += top_padding
        cv2.putText(
            preview,
            label,
            (label_x, label_y),
            font,
            font_scale,
            (0, 0, 0),
            max(2, line_thickness * 2),
            cv2.LINE_AA,
        )
        cv2.putText(
            preview,
            label,
            (label_x, label_y),
            font,
            font_scale,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    return preview


def show_segmentation(camera, detector):
    """Display the live camera feed with instance segmentation overlays."""
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    try:
        while True:
            frame = camera.capture_frame()
            detections, segmentation_masks = detector.detect(frame)
            preview = draw_segmentation_masks(
                frame,
                detections,
                segmentation_masks,
            )
            cv2.imshow(WINDOW_NAME, preview)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
    finally:
        cv2.destroyWindow(WINDOW_NAME)


def main():
    camera = Camera()
    detector = Detector(confidence=0.7)
    camera.start()

    try:
        show_segmentation(camera, detector)
    finally:
        camera.stop()


if __name__ == "__main__":
    main()
