from robot_command.rpl import *
from robot_waypoints import *


class RobotActions:
    def __init__(self, vision):
        self.vision = vision
        self.piece_count = {
            "white_pawn": 0,
            "black_pawn": 0,
            "white_rook": 0,
            "black_rook": 0,
            "white_knight": 0,
            "black_knight": 0,
            "white_bishop": 0,
            "black_bishop": 0,
            "white_queen": 0,
            "black_queen": 0,
            "white_king": 0,
            "black_king": 0
        }
    """
    Low-level robot actions.

    Replace the TODO sections with calibrated PathPilot
    movement commands and gripper control.
    """

    def pick(self, piece_name):
        """Pick up a chess piece."""
        sleep(2)  # Wait for vision to stabilize
        rough_location = self.vision.get_piece_location(piece_name)

        current_pose = get_pose()
        x = current_pose.x
        y = current_pose.y
        z = current_pose.z

        a = rough_location["a"]
        b = rough_location["b"]
        c = rough_location["c"]

        x += (rough_location["x"]*1000)  # Convert meters to mm
        y += (rough_location["y"]*1000)  # Convert meters to mm
        z += (rough_location["z"]*1000)  # Convert meters to mm

        if c > 0:
            y -= 40

        new_location_rough = {
            "x": x,
            "y": y,
            "z": z,
            "a": a,
            "b": b,
            "c": c
        }

        self.open_gripper()
        self.move_to_piece(new_location_rough)

        sleep(2)  # Wait for robot to stabilize
        fine_location = self.vision.get_piece_location(piece_name)

        current_pose = get_pose()
        x = current_pose.x
        y = current_pose.y
        z = current_pose.z
        a = current_pose.a
        b = current_pose.b
        c = current_pose.c

        if c > 0:
            x -= (fine_location["x"]*1000)
            y -= (fine_location["y"]*1000)
        else:
            x += (fine_location["x"]*1000)
            y += (fine_location["y"]*1000)
        z += (fine_location["z"]*1000)  # Convert meters to mm

        new_location_fine = {
            "x": x,
            "y": y,
            "z": z,
            "a": a,
            "b": b,
            "c": c
        }

        self.move_to_piece(new_location_fine)
        self.lower_to_piece(new_location_fine)
        self.close_gripper()
        self.lift_piece()

    def move_to_piece(self, location):
        """Move above requested chess piece."""

        x = location["x"]
        y = location["y"]
        z = location["z"] + 200
        a = location["a"]
        b = location["b"]
        c = location["c"]

        new_pose = p[x, y, z, a, b, c]
        movel(new_pose)


    def lower_to_piece(self, location):
        """Lower gripper to chess piece."""
        
        x = location["x"]
        y = location["y"]
        z = location["z"]
        a = location["a"]
        b = location["b"]
        c = location["c"]

        new_pose = p[x, y, z, a, b, c]
        movel(new_pose)

    def close_gripper(self):
        """Grip the chess piece."""
        set_digital_out("Grip_Open", False)  # Ensure open is off
        set_digital_out("Grip_Close", True)  # Close gripper

        # raise NotImplementedError("Implement close_gripper()")

    def lift_piece(self):
        """Lift the piece to a safe height"""
        current_pose = get_pose()
        x = current_pose.x
        y = current_pose.y
        z = current_pose.z
        a = current_pose.a
        b = current_pose.b
        c = current_pose.c

        new_pose = p[x, y, z + 100, a, b, c]
        movel(new_pose)

    def ramp_flip(self):
        """Flip the piece using the ramp."""
        top_of_ramp = p[449.0, 256.0, 300.0, 180.0, 0.0, -90.0]
        over_bottom_of_ramp = p[568.0, 256.0, 300.0, 180.0, 0.0, -90.0]
        bottom_of_ramp = p[568.0, 256.0, 225.0, 180.0, 0.0, -90.0]

        movel(top_of_ramp)
        self.open_gripper()

        movel(over_bottom_of_ramp)
        movel(bottom_of_ramp)
        self.close_gripper()
        movel(over_bottom_of_ramp)

    def unscramble(self, piece_name):
        # offset = OFFSET[piece_name] # Offset from King height
        offset = 0.0

        top_of_funnel = p[744.6, 265.8, 300.0+offset, 180.0, 0.0, -90.0]
        bottom_of_funnel = p[744.6, 265.8, 258.8+offset, 180.0, 0.0, -90.0]

        movel(top_of_funnel)
        self.open_gripper()
        movel(bottom_of_funnel)
        self.close_gripper()
        movel(top_of_funnel)



    def dock(self, piece_name):
        dock_pos = dock_positions[piece_name][self.piece_count[piece_name]]

        over_dock = p[dock_pos[0], dock_pos[1], dock_pos[2] + 150, dock_pos[3], dock_pos[4], dock_pos[5]]
        in_dock = p[dock_pos[0], dock_pos[1], dock_pos[2], dock_pos[3], dock_pos[4], dock_pos[5]]

        movel(over_dock)
        movel(in_dock)
        self.open_gripper()


    def open_gripper(self):
        """Release the held piece."""
        set_digital_out("Grip_Close", False)  # Ensure close is off
        set_digital_out("Grip_Open", True)  # Open gripper
        

        # raise NotImplementedError("Implement open_gripper()")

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

    def move_to_overview_position(self):
        """Move robot to known overview position."""
        overview_pos = j[-44.829, 31.729, -38.472, 0.0, 96.998, 45.175]
        movej(overview_pos)

        overview_exact = p[480.0, -480.0, 800.0, 180.0, 0, -90.0]
        movel(overview_exact)