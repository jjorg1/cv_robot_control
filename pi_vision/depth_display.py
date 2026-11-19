import cv2
import numpy as np


DEPTH_MEASUREMENT_SIZE = 20


def colorize_depth(depth):
    display = cv2.applyColorMap(
        depth.astype(np.uint8),
        cv2.COLORMAP_JET,
    )

    display[depth == 0] = (0, 0, 0)

    return display


def measure_detection_depths(
    detections,
    depth,
    source_shape,
    box_size=DEPTH_MEASUREMENT_SIZE,
):
    """Attach max depth from a rotated area mapped by normalized coordinates.

    The feeds need matching framing and orientation for this mapping to align.
    """
    source_height, source_width = source_shape[:2]
    if source_height <= 0 or source_width <= 0:
        raise ValueError("Source image dimensions must be positive")

    if depth is not None and (depth.ndim != 2 or depth.size == 0):
        raise ValueError("Depth frame must be a non-empty 2D array")

    measured = {}
    areas = {}

    for class_name, detection in detections.items():
        if detection is None:
            measured[class_name] = None
            continue

        measured_detection = dict(detection)
        measured_detection["depth"] = None

        if depth is not None:
            depth_height, depth_width = depth.shape
            center_x = detection["x"] * depth_width / source_width
            center_y = detection["y"] * depth_height / source_height
            polygon = cv2.boxPoints((
                (center_x, center_y),
                (box_size, box_size),
                detection["angle"],
            ))
            polygon = np.rint(polygon).astype(np.int32)

            mask = np.zeros(depth.shape, dtype=np.uint8)
            cv2.fillConvexPoly(mask, polygon, 255)

            valid_depths = depth[mask != 0]
            valid_depths = valid_depths[valid_depths > 0]
            if valid_depths.size:
                measured_detection["depth"] = int(valid_depths.max())

            areas[class_name] = polygon

        measured[class_name] = measured_detection

    return measured, areas


def draw_measurement_areas(
    display,
    detections,
    areas,
    depth_shape,
):
    depth_height, depth_width = depth_shape[:2]
    display_height, display_width = display.shape[:2]
    scale = np.array(
        [display_width / depth_width, display_height / depth_height]
    )

    for class_name, polygon in areas.items():
        points = np.rint(polygon * scale).astype(np.int32)
        cv2.polylines(display, [points], True, (0, 255, 255), 2)

        depth = detections[class_name]["depth"]
        depth_text = "n/a" if depth is None else str(depth)
        label = "{} depth: {}".format(class_name, depth_text)
        label_x = max(0, int(points[0, 0]))
        label_y = max(20, int(points[0, 1]))
        cv2.putText(
            display,
            label,
            (label_x, label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 255),
            1,
        )