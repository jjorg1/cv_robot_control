# detection_store.py
Uses threading to maintain detections. Stores detections in class `DetectionStore` with methods




## `__init__()`
Starts store in locked state. Initializes detection store.




## `update(detections)`
Performs deep copy on argument `detections`, copying to detection store.




## `get_piece(piece_name)`
Returns deep copy of most recent detection of piece of name `piece_name`.




## `get_all()`
Returns deep copy of all detections.