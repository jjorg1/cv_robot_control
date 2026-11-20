import cv2
import numpy as np


DEPTH_MEASUREMENT_SIZE = 20


def colorize_depth(depth):
    valid = np.isfinite(depth) & (depth > 0)

    display = np.zeros(depth.shape, dtype=np.uint8)

    if not np.any(valid):
        return cv2.cvtColor(display, cv2.COLOR_GRAY2BGR)

    values = depth[valid]

    low = np.percentile(values, 2)
    high = np.percentile(values, 98)

    if high <= low:
        display[valid] = 128
    else:
        normalized = np.clip(
            (depth - low) / (high - low),
            0,
            1
        )

        display[valid] = (
            normalized[valid] * 255
        ).astype(np.uint8)

    return cv2.applyColorMap(
        display,
        cv2.COLORMAP_JET
    )



def measure_detection_depths(
    detections,
    point_cloud,
    source_shape,
    box_size=DEPTH_MEASUREMENT_SIZE,
):
    """Attach representative XYZ coordinates to each detection."""

    source_height, source_width = source_shape[:2]

    if source_height <= 0 or source_width <= 0:
        raise ValueError("Source image dimensions must be positive")

    if point_cloud is not None:
        if (
            point_cloud.ndim != 3
            or point_cloud.shape[2] != 3
            or point_cloud.size == 0
        ):
            raise ValueError("Point cloud must have shape (height, width, 3)")

    measured = {}
    areas = {}

    for class_name, detection in detections.items():

        if detection is None:
            measured[class_name] = None
            continue

        measured_detection = dict(detection)
        measured_detection["xyz"] = None

        if point_cloud is not None:

            height, width, _ = point_cloud.shape

            center_x = detection["x"] * width / source_width
            center_y = detection["y"] * height / source_height

            polygon = cv2.boxPoints((
                (center_x, center_y),
                (box_size, box_size),
                detection["angle"],
            ))

            polygon = np.rint(polygon).astype(np.int32)

            mask = np.zeros((height, width), dtype=np.uint8)
            cv2.fillConvexPoly(mask, polygon, 255)

            region = point_cloud[mask != 0]

            valid = (
                np.isfinite(region).all(axis=1)
                & (region[:, 2] > 0)
            )

            valid_points = region[valid]

            if valid_points.size:
                xyz = np.median(valid_points, axis=0)

                measured_detection["xyz"] = {
                    "x": float(xyz[0]),
                    "y": float(xyz[1]),
                    "z": float(xyz[2]),
                }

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

    scale = np.array([
        display_width / depth_width,
        display_height / depth_height
    ])

    for class_name, polygon in areas.items():

        points = np.rint(polygon * scale).astype(np.int32)

        cv2.polylines(
            display,
            [points],
            True,
            (0, 255, 255),
            2
        )

        xyz = detections[class_name]["xyz"]

        if xyz is None:
            label = "{} XYZ: n/a".format(class_name)
        else:
            label = "{} X:{:.3f} Y:{:.3f} Z:{:.3f}".format(
                class_name,
                xyz["x"],
                xyz["y"],
                xyz["z"],
            )

        cv2.putText(
            display,
            label,
            (
                max(0, int(points[0, 0])),
                max(20, int(points[0, 1]))
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 255),
            1,
        )
