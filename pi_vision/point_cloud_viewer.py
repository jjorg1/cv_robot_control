from pathlib import Path

import cv2
import numpy as np

from cubeeye_video_receiver import CubeEyeVideoReceiver
from depth_display import measure_mask_depths


HOST = "0.0.0.0"
PORT = 5002
HEADER_HEIGHT = 132
MAX_DISPLAY_WIDTH = 960
MAX_DISPLAY_HEIGHT = 720
WINDOW_NAME = "CubeEye point cloud"
CALIBRATION_FILE = (
    Path(__file__).resolve().parent.parent
    / "cubeeye_to_pi_calibration.npz"
)


def load_calibration(calibration_file=CALIBRATION_FILE):
    """Load the CubeEye-to-Pi calibration used by the vision pipeline."""
    with np.load(calibration_file) as calibration:
        return {
            "rvec": calibration["rotation_vector"],
            "tvec": calibration["translation_vector"],
            "camera_matrix": calibration["camera_matrix"],
            "distortion": calibration["distortion"],
        }


def measure_point_at(point_cloud, x, y, calibration):
    """Measure one selected CubeEye pixel and project it into the Pi camera."""
    if (
        point_cloud.ndim != 3
        or point_cloud.shape[2] != 3
        or point_cloud.size == 0
    ):
        raise ValueError("Point cloud must have shape (height, width, 3)")

    height, width = point_cloud.shape[:2]
    if x < 0 or x >= width or y < 0 or y >= height:
        return None

    point = point_cloud[y, x].copy()
    mask = np.zeros((height, width), dtype=bool)
    mask[y, x] = True
    detections = {"hover": {}}
    measured = measure_mask_depths(
        detections,
        point_cloud,
        {"hover": mask},
    )["hover"].get("xyz")

    pi_pixel = None
    if np.isfinite(point).all() and point[2] > 0:
        projected, _ = cv2.projectPoints(
            point.reshape(1, 3),
            calibration["rvec"],
            calibration["tvec"],
            calibration["camera_matrix"],
            calibration["distortion"],
        )
        pi_pixel = projected.reshape(2)

    return {
        "pixel": (x, y),
        "point": point,
        "measured_xyz": measured,
        "pi_pixel": pi_pixel,
    }


def _format_vector(values):
    if values is None:
        return "n/a"
    return ", ".join(f"{float(value):.3f}" for value in values)


def _depth_image(point_cloud):
    depth = point_cloud[:, :, 2]
    valid = np.isfinite(point_cloud).all(axis=2) & (depth > 0.05)
    colors = np.zeros((*depth.shape, 3), dtype=np.uint8)
    if not np.any(valid):
        return colors

    low, high = np.percentile(depth[valid], (5, 95))
    if high <= low:
        normalized = np.full(depth.shape, 128, dtype=np.uint8)
    else:
        normalized = np.zeros(depth.shape, dtype=np.uint8)
        normalized[valid] = (
            np.clip((depth[valid] - low) / (high - low), 0.0, 1.0) * 255
        ).astype(np.uint8)

    colors = cv2.applyColorMap(normalized, cv2.COLORMAP_TURBO)
    colors[~valid] = (0, 0, 0)
    return colors


def show_point_cloud(receiver, calibration):
    """Display the live depth-colored cloud; click a pixel to measure it."""
    state = {"cloud": None, "selection": None, "scale": 1}

    def on_mouse(event, x, y, flags, parameter):
        _ = flags, parameter
        point_cloud = state["cloud"]
        if event != cv2.EVENT_LBUTTONDOWN or point_cloud is None:
            return

        column = x // state["scale"]
        row = (y - HEADER_HEIGHT) // state["scale"]
        height, width = point_cloud.shape[:2]
        if 0 <= column < width and 0 <= row < height:
            state["selection"] = (column, row)

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(WINDOW_NAME, on_mouse)

    try:
        while True:
            point_cloud = receiver.get_latest_point_cloud()
            if point_cloud is None:
                display = np.zeros(
                    (HEADER_HEIGHT + 360, 640, 3),
                    dtype=np.uint8,
                )
                cv2.putText(
                    display,
                    "Waiting for CubeEye stream...",
                    (12, 38),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )
            else:
                state["cloud"] = point_cloud
                height, width = point_cloud.shape[:2]
                scale = max(
                    1,
                    min(
                        8,
                        MAX_DISPLAY_WIDTH // width,
                        MAX_DISPLAY_HEIGHT // height,
                    ),
                )
                state["scale"] = scale
                cloud_image = cv2.resize(
                    _depth_image(point_cloud),
                    (width * scale, height * scale),
                    interpolation=cv2.INTER_NEAREST,
                )
                header = np.zeros(
                    (HEADER_HEIGHT, width * scale, 3),
                    dtype=np.uint8,
                )
                lines = ["Depth-colored CubeEye cloud | click a point | Q quits"]

                selection = state["selection"]
                if selection is not None:
                    column, row = selection
                    result = measure_point_at(
                        point_cloud,
                        column,
                        row,
                        calibration,
                    )
                    if result is None:
                        state["selection"] = None
                    else:
                        point = result["point"]
                        measured_xyz = result["measured_xyz"]
                        lines.extend(
                            (
                                f"Grid pixel (x,y): {column}, {row}",
                                f"Raw XYZ (m): {_format_vector(point)}",
                                # "measure_mask_depths XYZ (m): "
                                # + _format_vector(
                                #     tuple(measured_xyz.values())
                                #     if measured_xyz
                                #     else None
                                # ),
                                "Calibrated Pi pixel (u,v): "
                                + _format_vector(result["pi_pixel"]),
                            )
                        )
                        marker = (
                            column * scale + scale // 2,
                            row * scale + scale // 2,
                        )
                        cv2.drawMarker(
                            cloud_image,
                            marker,
                            (255, 255, 255),
                            cv2.MARKER_CROSS,
                            max(8, scale * 3),
                            1,
                        )

                for index, line in enumerate(lines):
                    cv2.putText(
                        header,
                        line,
                        (10, 22 + index * 25),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.48,
                        (255, 255, 255),
                        1,
                        cv2.LINE_AA,
                    )
                display = cv2.vconcat((header, cloud_image))

            cv2.imshow(WINDOW_NAME, display)
            key = cv2.waitKey(30) & 0xFF
            if key in (ord("q"), 27):
                break
    finally:
        cv2.destroyWindow(WINDOW_NAME)


def main():
    calibration = load_calibration()
    receiver = CubeEyeVideoReceiver(host=HOST, port=PORT)
    receiver.start()

    try:
        show_point_cloud(receiver, calibration)
    finally:
        receiver.stop()


if __name__ == "__main__":
    main()
