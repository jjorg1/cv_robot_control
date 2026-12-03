import threading
import time
import cv2
import numpy as np
from pathlib import Path

from camera import Camera
from detector import Detector
from detection_store import DetectionStore
from tcp_server import TCPVisionServer

from cubeeye_video_receiver import CubeEyeVideoReceiver


HOST = "192.168.50.1"
PORT = 5000
CALIBRATION_FILE = (
    Path(__file__).resolve().parent.parent
    / "cubeeye_to_pi_calibration.npz"
)
POINT_STEP = 4


class SystemMonitor:
    """Read lightweight Linux system and process resource metrics."""

    def __init__(self):
        self.previous_cpu_times = None

    @staticmethod
    def _cpu_times():
        fields = Path("/proc/stat").read_text().splitlines()[0].split()
        values = [int(value) for value in fields[1:]]
        idle = values[3] + (values[4] if len(values) > 4 else 0)
        return sum(values[:8]), idle

    @staticmethod
    def _memory():
        memory = {}
        for line in Path("/proc/meminfo").read_text().splitlines():
            key, value = line.split(":", 1)
            memory[key] = int(value.strip().split()[0]) * 1024

        total = memory["MemTotal"]
        available = memory["MemAvailable"]
        return total - available, total

    @staticmethod
    def _process_memory():
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) * 1024
        return None

    @staticmethod
    def _temperature():
        zones = sorted(Path("/sys/class/thermal").glob("thermal_zone*/temp"))
        for temperature_path in zones:
            zone_type_path = temperature_path.parent / "type"
            zone_type = (
                zone_type_path.read_text().strip().lower()
                if zone_type_path.exists()
                else ""
            )
            if "cpu" in zone_type or "soc" in zone_type or not zone_type:
                temperature = int(temperature_path.read_text().strip())
                return temperature / 1000 if temperature > 1000 else float(temperature)
        return None

    def sample(self):
        current_cpu_times = self._cpu_times()
        cpu_percent = None
        if self.previous_cpu_times is not None:
            total_delta = current_cpu_times[0] - self.previous_cpu_times[0]
            idle_delta = current_cpu_times[1] - self.previous_cpu_times[1]
            if total_delta > 0:
                cpu_percent = 100 * (1 - idle_delta / total_delta)
        self.previous_cpu_times = current_cpu_times

        used_memory, total_memory = self._memory()
        process_memory = self._process_memory()

        return {
            "cpu_percent": cpu_percent,
            "ram_used_gib": used_memory / (1024 ** 3),
            "ram_total_gib": total_memory / (1024 ** 3),
            "ram_percent": 100 * used_memory / total_memory,
            "process_ram_gib": process_memory / (1024 ** 3)
            if process_memory is not None
            else None,
            "temperature_c": self._temperature(),
        }


def load_calibration(calibration_file=CALIBRATION_FILE):
    """Load the calibrated CubeEye-to-Pi camera projection."""

    calibration = np.load(calibration_file)

    return {
        "rvec": calibration["rotation_vector"],
        "tvec": calibration["translation_vector"],
        "camera_matrix": calibration["camera_matrix"],
        "distortion": calibration["distortion"],
    }


def draw_detections(frame, detections):
    """Draw compact class and confidence tags above the masked point cloud."""
    preview = frame.copy()
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.35, min(0.5, frame.shape[0] / 480 * 0.45))

    for class_name, detection in detections.items():
        if detection is None:
            continue

        x = int(round(detection["x"]))
        y = int(round(detection["y"]))
        label = f"{class_name} {detection['confidence']:.0%}"
        (text_width, text_height), _ = cv2.getTextSize(
            label,
            font,
            font_scale,
            1,
        )
        x = min(max(0, x - text_width // 2), frame.shape[1] - text_width - 1)
        y = y - 6 if y - text_height - 6 >= text_height else y + text_height + 8
        y = min(max(text_height + 2, y), frame.shape[0] - 2)

        cv2.putText(
            preview,
            label,
            (x, y),
            font,
            font_scale,
            (0, 0, 0),
            3,
            cv2.LINE_AA,
        )
        cv2.putText(
            preview,
            label,
            (x, y),
            font,
            font_scale,
            (0, 255, 255),
            1,
            cv2.LINE_AA,
        )

    return preview


def draw_piece_table(frame, detections, system_metrics, panel_width=470):
    """Create a sidebar listing piece locations and system resource usage."""
    height = frame.shape[0]
    panel = np.full((height, panel_width, 3), (28, 28, 28), dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.36
    thickness = 1
    row_height = max(18, height // 20)

    cv2.putText(
        panel,
        "Detected pieces",
        (14, 28),
        font,
        0.58,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.line(panel, (12, 40), (panel_width - 12, 40), (90, 90, 90), 1)

    columns = (
        ("Piece", 14),
        ("Conf", 142),
        ("X", 222),
        ("Y", 300),
        ("Z (m)", 378),
    )
    header_y = 60
    for label, x in columns:
        cv2.putText(
            panel,
            label,
            (x, header_y),
            font,
            font_scale,
            (170, 190, 190),
            thickness,
            cv2.LINE_AA,
        )

    rows = [
        (name, detection)
        for name, detection in detections.items()
        if detection is not None
    ]
    rows.sort(key=lambda item: item[0])

    if not rows:
        cv2.putText(
            panel,
            "No pieces detected",
            (14, header_y + row_height),
            font,
            font_scale,
            (180, 180, 180),
            thickness,
            cv2.LINE_AA,
        )

    for index, (class_name, detection) in enumerate(rows):
        baseline = header_y + (index + 1) * row_height
        if baseline >= height - 4:
            break

        xyz = detection.get("xyz")
        values = (
            class_name,
            f"{detection['confidence']:.0%}",
            f"{xyz['x']:.3f}" if xyz else "--",
            f"{xyz['y']:.3f}" if xyz else "--",
            f"{xyz['z']:.3f}" if xyz else "--",
        )
        for value, (_, x) in zip(values, columns):
            cv2.putText(
                panel,
                value,
                (x, baseline),
                font,
                font_scale,
                (235, 235, 235),
                thickness,
                cv2.LINE_AA,
            )

    metrics_y = max(
        header_y + row_height * (min(len(rows), 12) + 2),
        height - 76,
    )
    metrics_y = min(metrics_y, height - 68)
    cv2.line(
        panel,
        (12, metrics_y - 18),
        (panel_width - 12, metrics_y - 18),
        (90, 90, 90),
        1,
    )
    cv2.putText(
        panel,
        "System usage",
        (14, metrics_y),
        font,
        0.43,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )

    cpu = (
        f"{system_metrics['cpu_percent']:.0f}%"
        if system_metrics["cpu_percent"] is not None
        else "--"
    )
    temp = (
        f"{system_metrics['temperature_c']:.1f} C"
        if system_metrics["temperature_c"] is not None
        else "N/A"
    )
    app_ram = (
        f"{system_metrics['process_ram_gib']:.2f} GiB"
        if system_metrics["process_ram_gib"] is not None
        else "N/A"
    )
    metric_lines = (
        (
            f"CPU: {cpu}",
            f"RAM: {system_metrics['ram_used_gib']:.1f}/"
            f"{system_metrics['ram_total_gib']:.1f} GiB "
            f"({system_metrics['ram_percent']:.0f}%)",
        ),
        (
            f"App RAM: {app_ram}",
            f"CPU temp: {temp}",
        ),
    )
    metric_row_height = 18
    for row_index, values in enumerate(metric_lines, start=1):
        baseline = metrics_y + row_index * metric_row_height
        for text, x in zip(values, (14, 240)):
            cv2.putText(
                panel,
                text,
                (x, baseline),
                font,
                font_scale,
                (220, 220, 220),
                thickness,
                cv2.LINE_AA,
            )

    return panel


def measure_mask_depths(detections, point_cloud, segmentation_masks):
    """Attach median CubeEye XYZ values from each segmentation mask."""
    if point_cloud is None:
        return detections

    for class_name, detection in detections.items():
        if detection is None:
            continue

        mask = segmentation_masks.get(class_name)
        if mask is None:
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
        if len(valid_samples):
            xyz = np.median(valid_samples, axis=0)
            detection["xyz"] = {
                "x": float(xyz[0]),
                "y": float(xyz[1]),
                "z": float(xyz[2]),
            }

    return detections


def overlay_point_cloud(
    frame,
    point_cloud,
    calibration,
    segmentation_masks=None,
    point_step=POINT_STEP,
):
    """Project only points that lie within a segmentation mask."""
    if point_cloud is None:
        return frame

    if (
        point_cloud.ndim != 3
        or point_cloud.shape[2] != 3
        or point_cloud.size == 0
    ):
        raise ValueError("Point cloud must have shape (height, width, 3)")

    sampled = point_cloud[::point_step, ::point_step]
    points = sampled.reshape(-1, 3)

    valid = (
        np.isfinite(points).all(axis=1)
        & (points[:, 2] > 0.05)
    )
    points = points[valid]

    if len(points) == 0:
        return frame

    projected, _ = cv2.projectPoints(
        points,
        calibration["rvec"],
        calibration["tvec"],
        calibration["camera_matrix"],
        calibration["distortion"],
    )
    projected = projected.reshape(-1, 2)

    u = np.rint(projected[:, 0]).astype(int)
    v = np.rint(projected[:, 1]).astype(int)
    height, width = frame.shape[:2]

    inside = (
        (u >= 0)
        & (u < width)
        & (v >= 0)
        & (v < height)
    )
    u = u[inside]
    v = v[inside]
    depths = points[inside, 2]

    if not segmentation_masks:
        return frame

    mask_union = np.zeros((height, width), dtype=bool)

    for mask in segmentation_masks.values():
        if mask is None:
            continue

        if mask.shape != (height, width):
            mask = cv2.resize(
                mask.astype(np.uint8),
                (width, height),
                interpolation=cv2.INTER_NEAREST,
            ).astype(bool)

        mask_union |= mask

    if not np.any(mask_union):
        return frame

    in_mask = mask_union[v, u]
    u = u[in_mask]
    v = v[in_mask]
    depths = depths[in_mask]

    if len(u) == 0:
        return frame

    finite_depths = depths[np.isfinite(depths)]
    if finite_depths.size:
        low = float(np.percentile(finite_depths, 10))
        high = float(np.percentile(finite_depths, 90))
        if high <= low:
            normalized = np.zeros_like(depths)
        else:
            normalized = np.clip((depths - low) / (high - low), 0.0, 1.0)
    else:
        normalized = np.zeros_like(depths)

    overlay = frame.copy()
    color_values = (normalized * 179).astype(np.uint8).reshape(-1, 1)
    color_map = cv2.applyColorMap(
        color_values,
        cv2.COLORMAP_TURBO,
    ).reshape(-1, 3)

    for x, y, color in zip(u, v, color_map):
        cv2.circle(
            overlay,
            (int(x), int(y)),
            1,
            tuple(int(channel) for channel in color),
            -1,
        )

    return overlay


def vision_loop(
    camera,
    detector,
    store,
    cubeeye,
    stop_event,
    calibration,
):
    cv2.namedWindow("Robot Vision Monitoring", cv2.WINDOW_NORMAL)
    system_monitor = SystemMonitor()
    system_metrics = system_monitor.sample()
    last_metrics_update = time.monotonic()

    while not stop_event.is_set():

        # Normal camera image
        frame = camera.capture_frame()

        # Run existing YOLO detection.
        detections, segmentation_masks = detector.detect(frame)

        # Get newest CubeEye point cloud without blocking.
        point_cloud = cubeeye.get_latest_point_cloud()

        now = time.monotonic()
        if now - last_metrics_update >= 1.0:
            system_metrics = system_monitor.sample()
            last_metrics_update = now

        detections = measure_mask_depths(
            detections,
            point_cloud,
            segmentation_masks,
        )

        preview = overlay_point_cloud(
            frame,
            point_cloud,
            calibration,
            segmentation_masks,
        )

        # Detection boxes and labels belong above all overlays.
        preview = draw_detections(preview, detections)

        store.update(detections)

        height = preview.shape[0]
        title_scale = max(0.8, min(1.2, height / 480))
        cv2.putText(
            preview,
            "Robot Vision",
            (12, round(38 * title_scale)),
            cv2.FONT_HERSHEY_SIMPLEX,
            title_scale,
            (0, 255, 255),
            max(2, round(title_scale * 2.5)),
            cv2.LINE_AA,
        )
        table = draw_piece_table(preview, detections, system_metrics)
        display = cv2.hconcat((preview, table))
        cv2.imshow(
            "Robot Vision Monitoring",
            display
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            stop_event.set()
            break


def main():

    camera = Camera()
    detector = Detector()
    store = DetectionStore()
    calibration = load_calibration()

    stop_event = threading.Event()

    cubeeye = CubeEyeVideoReceiver(
        host="0.0.0.0",
        port=5002,
    )

    server = None
    vision_thread = None
    server_thread = None

    try:

        print("Starting normal camera...")
        camera.start()

        print("Starting CubeEye video receiver...")
        cubeeye.start()

        print("Starting vision server...")

        server = TCPVisionServer(
            host=HOST,
            port=PORT,
            detection_store=store,
        )

        server_thread = threading.Thread(
            target=server.serve_forever,
            name="vision-server",
            daemon=True,
        )

        server_thread.start()

        print("Vision server started.")

        vision_thread = threading.Thread(
            target=vision_loop,
            args=(
                camera,
                detector,
                store,
                cubeeye,
                stop_event,
                calibration,
            ),
            name="vision",
            daemon=True,
        )

        vision_thread.start()

        print("All systems started.")
        print("Press q in the video window or Ctrl+C to stop.")

        # Keep main alive while the other threads operate
        while not stop_event.is_set():
            time.sleep(0.2)

    except KeyboardInterrupt:
        print("\nShutting down...")

    finally:

        print("Signalling threads to stop...")
        stop_event.set()

        # Stop CubeEye receiver
        cubeeye.stop()

        # Stop vision thread
        if vision_thread is not None:
            vision_thread.join(timeout=3)

        if vision_thread is not None and vision_thread.is_alive():
            print("WARNING: Vision thread still running.")
        else:
            camera.stop()
            print("Normal camera stopped.")

        # Stop TCP server
        if server is not None:
            server.shutdown()
            server.server_close()

        if server_thread is not None:
            server_thread.join(timeout=3)

        cv2.destroyAllWindows()

        print("Shutdown complete.")


if __name__ == "__main__":
    main()
