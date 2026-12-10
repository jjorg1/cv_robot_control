from robot_command.rpl import *

class ChessSequences:
    def __init__(self, vision, robot):
        self.vision = vision
        self.robot = robot

    def pick_and_place(self, piece_name, output_name):
        """Pick up a chess piece and place it in the output location."""

        notify(f"Requesting location of {piece_name}...")

        # Ask the Pi for pieces latest location
        location = self.vision.get_piece_location(piece_name)

        if location is None:
            notify(f"Could not find {piece_name}. Aborting sequence.")
            return False

        # Validate response before any robot movement. 
        required_fields = ("x", "y", "angle")
        if not all (field in location for field in required_fields):
            notify(f"Invalid location data received for {piece_name}.")
            return False

        notify(f"Picking up {piece_name}...")

        # Pick up the piece
        self.robot.move_to_piece(location)
        self.robot.lower_to_piece(location)
        self.robot.close_gripper()
        self.robot.lift_piece()

        # Place at destination
        self.robot.ramp_flip()
        self.robot.move_to_output(output_name)
        self.robot.lower_to_output(output_name)
        self.robot.open_gripper()
        self.robot.retreat_from_output()


    def move_black_pawn(self):
        return self.pick_and_place(
            piece_name="black_pawn",
            output_name="black_pawn_output"
        )

    def move_white_pawn(self):
        return self.pick_and_place(
            piece_name="white_pawn",
            output_name="white_pawn_output"
        )

    def run_example(self):
        """Run a simple example sequence."""

        if not self.move_black_pawn():
            return False

        if not self.move_white_pawn():
            return False

        return True

    def test_sequence(self):
        """Run a test sequence to verify robot movement."""

        self.robot.move_to_overview_position()

        self.robot.pick("white_queen")

        self.robot.move_to_overview_position()

    def pick_and_dock(self):
        """Pick up a piece, unscramble it, and place it in the dock."""

        self.robot.move_to_overview_position()
        self.robot.pick("white_king")
        self.robot.move_to_overview_position()
        self.robot.unscramble("white_king")
        self.robot.dock("white_king")