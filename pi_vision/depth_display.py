import cv2
import numpy as np
from offsets import *


DEPTH_MEASUREMENT_SIZE = 10

x_offset = X_OFFSET
y_offset = Y_OFFSET
z_offset = Z_OFFSET


def measure_mask_depths(detections, point_cloud, segmentation_masks):
    """Attach median CubeEye XYZ values from each segmentation mask."""
    if point_cloud is None:
        return detections

    for class_name, class_detections in detections.items():
        masks = segmentation_masks.get(class_name)
        if masks is None:
            continue

        instances = (
            class_detections
            if isinstance(class_detections, list)
            else [class_detections]
        )
        instance_masks = masks if isinstance(masks, list) else [masks]
        if len(instances) != len(instance_masks):
            raise ValueError(
                f"Detection and mask counts differ for {class_name}"
            )

        for detection, mask in zip(instances, instance_masks):
            if detection is None:
                continue

            if mask.shape != point_cloud.shape[:2]:
                mask = cv2.resize(
                    mask.astype(np.uint8),
                    (point_cloud.shape[1], point_cloud.shape[0]),
                    interpolation=cv2.INTER_NEAREST,
                ).astype(bool)

            samples = point_cloud[mask]
            valid = (
                np.isfinite(samples).all(axis=1)
                & (samples[:, 2] > 0)
            )
            valid_samples = samples[valid]
            if not len(valid_samples):
                continue

            z_5 = np.percentile(valid_samples[:, 2], 5)
            z_tolerance = 0.01
            near_surface = (
                np.abs(valid_samples[:, 2] - z_5) <= z_tolerance
            )
            is_pawn = class_name in ("black_pawn", "white_pawn")
            if is_pawn:
                xy_points = valid_samples[:, :2].copy()
                xy_points[:, 1] *= -1
                centroid = np.mean(xy_points, axis=0)

                measured_x = centroid[0] + x_offset
                measured_y = centroid[1] + y_offset

                print(measured_y)
                centered_points = xy_points - centroid
                _, singular_values, right_vectors = np.linalg.svd(
                    centered_points,
                    full_matrices=False,
                )
                if singular_values[0] > 0:
                    centerline = right_vectors[0]
                    angle = np.degrees(
                        np.arctan2(centerline[1], centerline[0])
                    ) % 180.0
                    if measured_y - y_offset > 0.05:
                        c = angle if angle > 0 else 180.0
                    else:
                        c = angle - 180.0
                else:
                    c = 90.0 if measured_y - y_offset > 0.05 else -90.0

                measured_x -= x_offset
                measured_y -= y_offset




                # print(c)
                # print(np.cos(np.radians(c+180))*90)


            else:
                xy = valid_samples[near_surface]
                measured_x = np.median(xy[:, 0]) + x_offset # ADJUST AFTER CONFIRMING PAWNS
                measured_y = -np.median(xy[:, 1]) + y_offset
                c = 90.0 if measured_y - y_offset > 0.05 else -90.0

            median_z = -z_5 + z_offset

            if class_name in ("black_king", "white_king"):
                median_z -= 0.00
            elif is_pawn:
                median_z -= 0.005
            elif class_name in ("black_knight", "white_knight"):
                median_z -= 0.010

            a = 180.0
            b = 0.0

            detection["xyzabc"] = {
                "x": float(measured_x),
                "y": float(measured_y),
                "z": float(median_z),
                "a": float(a),
                "b": float(b),
                "c": float(c),
            }

    return detections


# def measure_detection_depths(
#     detections,
#     point_cloud,
#     source_shape,
#     box_size=DEPTH_MEASUREMENT_SIZE,
# ):
#     """Attach representative XYZ coordinates to each detection."""

#     source_height, source_width = source_shape[:2]

#     if source_height <= 0 or source_width <= 0:
#         raise ValueError("Source image dimensions must be positive")

#     if point_cloud is not None:
#         if (
#             point_cloud.ndim != 3
#             or point_cloud.shape[2] != 3
#             or point_cloud.size == 0
#         ):
#             raise ValueError("Point cloud must have shape (height, width, 3)")

#     measured = {}
#     areas = {}

#     for class_name, detection in detections.items():

#         if detection is None:
#             measured[class_name] = None
#             continue

#         measured_detection = dict(detection)
#         measured_detection["xyz"] = None

#         if point_cloud is not None:

#             height, width, _ = point_cloud.shape

#             center_x = detection["x"] * width / source_width
#             center_y = detection["y"] * height / source_height

#             polygon = cv2.boxPoints((
#                 (center_x, center_y),
#                 (box_size, box_size),
#                 detection["angle"],
#             ))

#             polygon = np.rint(polygon).astype(np.int32)

#             mask = np.zeros((height, width), dtype=np.uint8)
#             cv2.fillConvexPoly(mask, polygon, 255)

#             region = point_cloud[mask != 0]

#             valid = (
#                 np.isfinite(region).all(axis=1)
#                 & (region[:, 2] > 0)
#             )

#             valid_points = region[valid]

#             if valid_points.size:
#                 xyz = np.median(valid_points, axis=0)

#                 measured_detection["xyz"] = {
#                     "x": float(xyz[0]),
#                     "y": float(xyz[1]),
#                     "z": float(xyz[2]),
#                 }

#             areas[class_name] = polygon

#         measured[class_name] = measured_detection

#     return measured, areas
