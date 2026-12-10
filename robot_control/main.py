from robot_command.rpl import *
set_units("mm", "deg", "s")

from tcp_client import TCPClient
from vision_client import VisionClient
from robot_actions import RobotActions
from sequences import ChessSequences
from tof_cubeeye import ToFCubeEye
from object_finder import ObjectFinder
import config



def main():
    tcp = TCPClient(config.PI_HOST, config.PI_PORT)
    tcp.connect()



    try:
        # camera.start()
        # depth = camera.get_depth_frame()

        # if depth is not None:
        #     notify("Depth frame shape:", depth.shape)
        #     notify("Raw depth value:", depth[240, 320])

        vision = VisionClient(tcp)
        tof = ToFCubeEye()
        object_finder = ObjectFinder(
            vision=vision,
            tof=tof,
        )


        # try:
        #     result = object_finder.find_object("black pawn")

        #     if result is None:
        #         notify("Black pawn not detected")
        #         return

        #     notify("Vision: " + str(result["vision_location"]))
        #     notify("Depth: " + str(result["depth_reading"]))
        #     notify(
        #         "Robot coordinates: "
        #         + str(result["robot_coordinates"])
        #     )

        # except (ConnectionError, TimeoutError, RuntimeError, ValueError) as exc:
        #     notify("Object finder error: " + str(exc))

        robot = RobotActions(vision)

        chess = ChessSequences(
            vision=vision, 
            robot=robot)

        chess.test_sequence()

    finally:
        tcp.close()
        # camera.stop()

    exit()


def on_abort():
    # Add appropriate project-specific cleanup
    pass


def on_pause():
    # Add appropriate project-specific pause handling
    pass
