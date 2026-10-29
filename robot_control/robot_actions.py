from robot_command.rpl import *


class RobotActions:
    """
    Low-level robot actions.

    Replace the TODO sections with calibrated PathPilot
    movement commands and gripper control.
    """

    def move_to_piece(self, location):
        """Move above requested chess piece."""

        x = location ["x"]
        y = location ["y"]
        angle = location ["angle"]

        # TODO:
        # Convert piece's coordinates to robot coordinate system
        # if they are not aleady robot-space coordinates. (They're not.)
        #
        # Move to a safe approach position above the piece.
        # Example concept: movel(calibrated_pose)

        raise NotImplementedError("Implement move_to_piece()")

    def lower_to_piece(self, location):
        """Lower gripper to chess piece."""

        # TODO: Move down to the calibrated pickup height.
        raise NotImplementedError("Implement lower_to_piece()")

    def close_gripper(self):
        """Grip the chess piece."""

        # TODO: Add gripper close command.
        raise NotImplementedError("Implement close_gripper()")

    def lift_piece(self):
        """Lift the piece to a safe height"""

        # TODO: Move vertically to a safe height.
        raise NotImplementedError("Implement lift_piece()")

    def ramp_flip(self):
        """Flip the piece using the ramp."""

        # TODO: Implement ramp flip logic.
        raise NotImplementedError("Implement ramp_flip()")

    def move_to_output(self, output_name):
        """Move held piece to named output location."""

        # TODO: Look up destination pose and move there.
        raise NotImplementedError("Implement move_to_output()")

    def lower_to_output(self, output_name):
        """Lower held piece to named output location."""

        # TODO: Move down to the destination placement height.
        raise NotImplementedError("Implement lower_to_output()")

    def open_gripper(self):
        """Release the held piece."""

        # TODO: Add gripper open command.
        raise NotImplementedError("Implement open_gripper()")

    def retreat_from_output(self):
        """Move away from destination after releasing"""

        # TODO: Move vertically to a safe height.
        raise NotImplementedError("Implement retreat_from_output()")

    def move_to_safe_position(self):
        """Move robot to known safe position."""
        safe_point = j[2.324, 3.639, 7.568, -2.105, -3.707, 61.069]
        movej(safe_point)
        # TODO: Move to your defined safe pose.
        # raise NotImplementedError("Implement move_to_safe_position()")

    def move_to_test_position(self):
        """Move robot to known test position."""
        test_pos = j[-8.841, 3.639, 18.218, -25.258, -3.707, 46.167]
        movej(test_pos)