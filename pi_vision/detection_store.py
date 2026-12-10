from threading import Lock
from copy import deepcopy
from math import hypot
from offsets import *

CAMERA_PREFERENCE_RADIUS = 0.050
MAX_MISSED_FRAMES = 2


class DetectionStore:
    def __init__(self):
        self._lock = Lock()
        self._detections = {}
        self._missed_frames = {}

    def update(self, detections):
        with self._lock:
            piece_names = self._detections.keys() | detections.keys()
            for piece_name in piece_names:
                detection = self._select_detection(
                    detections.get(piece_name)
                )
                if detection is not None:
                    self._detections[piece_name] = deepcopy(detection)
                    self._missed_frames.pop(piece_name, None)
                    continue

                if piece_name not in self._detections:
                    continue

                missed_frames = self._missed_frames.get(piece_name, 0) + 1
                if missed_frames > MAX_MISSED_FRAMES:
                    del self._detections[piece_name]
                    self._missed_frames.pop(piece_name, None)
                else:
                    self._missed_frames[piece_name] = missed_frames

    @staticmethod
    def _select_detection(instances):
        if not isinstance(instances, list):
            return instances

        candidates = [
            detection for detection in instances
            if detection is not None
        ]
        if not candidates:
            return None

        under_camera = []
        for detection in candidates:
            xyzabc = detection.get("xyzabc")
            if xyzabc is None:
                continue
            if abs(hypot(xyzabc["x"], xyzabc["y"]) - hypot(X_OFFSET, Y_OFFSET)) <= CAMERA_PREFERENCE_RADIUS:
                under_camera.append(detection)

        if under_camera != []:
            return max(
                under_camera,
                key=lambda detection: detection["confidence"],
            )
        else:
            return max(
                candidates,
                key=lambda detection: detection["confidence"],
            )

    def get_piece(self, piece_name):
        with self._lock:
            return deepcopy(
                self._detections.get(piece_name)
            )

    def get_all(self):
        with self._lock:
            return deepcopy(self._detections)