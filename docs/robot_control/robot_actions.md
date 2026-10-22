# robot_actions.py
Contains low level robot actions. Uses PathPilot commands to guide Tormach ZA6 robotic arm. Defines class `RobotActions` to contain movement commands.

## `move_to_piece(self, location)`
Moves to safe position above requested chess piece. Need to convert piece coordinates to robot coordinate system. **NOT IMPLEMENTED!!!**

## `lower_to_piece(self, location)`
Lowers gripper to chess piece. **NOT IMPLEMENTED!!!**

## `close_gripper(self)`
**NOT IMPLEMENTED!!!**

## `lift_piece(self)`
Lifts piece to safe height. **NOT IMPLEMENTED!!!**

## `ramp_flip(self)`
Places pawn at top of ramp, picks it up again at the bottom. **NOT IMPLEMENTED!!!**

## `move_to_output(self, output_location)`
Moves held piece to safe height above output location. **NOT IMPLEMENTED!!!**

## `lower_to_output(self, output_location)`
Lowers held piece to destination placement height. **NOT IMPLEMENTED!!!**

## `open_gripper(self)`
**NOT IMPLEMENTED!!!**

## `retreat_from_output(self)`
Moves away from destination after releasing. **NOT IMPLEMENTED!!!**

## `move_to_safe_position(self)`
Moves arm to known safe position. **NOT IMPLEMENTED!!!**