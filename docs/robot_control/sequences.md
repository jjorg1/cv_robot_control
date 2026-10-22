# sequences.py
Establishes class `ChessSequences` to simplify use of `RobotActions`.

## `__init__(self, vision, robot)`
Use variables from `RobotActions`!


## `pick_and_place(self, piece_name, output_name)`
Picks up a chess piece and place it in the output location. Calls `get_piece_location(piece_name)` to find piece, and if found, runs:
* `move_to_piece(location)`
* `lower_to_piece(location)`
* `close_gripper()`
* `lift_piece()`
* `ramp_flip()`
* `move_to_output(output_name)`
* `lower_to_output(output_name)`
* `open_gripper()`
* `retreat_from_output()`

## `move_black_pawn(self)`
Calls `pick_and_place(piece_name, output_name)` in a clearer way.

