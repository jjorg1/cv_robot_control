# detection_store.py
Uses threading to maintain detections. Stores detections in class `DetectionStore` with methods




## `__init__()`
Starts store in locked state. Initializes detection store.




## `update(detections)`
Selects one instance for each piece and stores a deep copy. When one or more
instances have measured XY coordinates within a 0.050 m radius of the camera
origin, it chooses the highest-confidence instance in that circle. Otherwise,
it chooses the highest-confidence instance overall. A stored detection is
kept through two consecutive updates without that piece, then removed on the
third missed update. A new detection resets its missed-frame count.




## `get_piece(piece_name)`
Returns deep copy of most recent detection of piece of name `piece_name`.




## `get_all()`
Returns deep copy of all detections.