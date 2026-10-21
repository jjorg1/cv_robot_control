from threading import Lock
from copy import deepcopy


class DetectionStore:
    def __init__(self):
        self._lock = Lock()
        self._detections = {}

    def update(self, detections):
        with self._lock:
            self._detections = deepcopy(detections)

    def get_piece(self, piece_name):
        with self._lock:
            return deepcopy(
                self._detections.get(piece_name)
            )

    def get_all(self):
        with self._lock:
            return deepcopy(self._detections)