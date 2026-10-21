from robot_command.rpl import *

from tcp_client import TCPClient
from vision_client import VisionClient
from robot_actions import RobotActions
from sequences import ChessSequences
import config


def main():
    tcp = TCPClient(config.PI_HOST, config.PI_PORT)
    tcp.connect()

    try:
        vision = VisionClient(tcp)
        robot = RobotActions()

        chess = ChessSequences(
            vision=vision, 
            robot=robot)

        chess.run_example()

    finally:
        tcp.close()


def on_abort():
    # Add appropriate project-specific cleanup
    pass


def on_pause():
    # Add appropriate project-specific pause handling
    pass