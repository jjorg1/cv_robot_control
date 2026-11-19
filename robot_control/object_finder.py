class ObjectFinder:
    """Combines Pi vision detections with CubeEye depth readings."""

    def __init__(self, vision, tof):
        self.vision = vision
        self.tof = tof

    def find_depth(self, pixel_location=None):
        """Use the vision detection's depth, or fall back to CubeEye center."""
        if pixel_location is not None and "depth" in pixel_location:
            return {
                "depth": pixel_location["depth"],
                "source": "cubeeye_detection_area",
            }

        reading = self.tof.get_reading()

        return {
            "depth": reading["depth"],
            "depth_pixel_x": reading["x"],
            "depth_pixel_y": reading["y"],
            "timestamp": reading.get("timestamp"),
            "source": "cubeeye_center_pixel",
        }

    def transform_to_robot_coordinates(
        self, pixel_location, depth_reading
    ):
        """Placeholder for camera-to-robot coord transformation
        
        TODO:
        1.  Calibrate cam relative to robot.
        2.  Convert vision pixel coordinates and depth into
            common camera coord system.
        3.  Transform camera coordinates into robot coordinates

        Returns None for robot coordinates until transform
        is implemented, preventing placeholder values from being
        mistaken for valid robot positions.
        """
        return {
            "x": None,
            "y": None,
            "z": None,
            "angle": pixel_location.get("angle"),
            "valid": False,
            "reason": "Camera-to-robot-transformation not implemented",
            "source_pixel_x": pixel_location.get("x"),
            "source_pixel_y": pixel_location.get("y"),
            "source_depth": depth_reading.get("depth"),
        }

    def find_object(self, piece_name):
        """Find a piece using vision, obtain depth, and prepare result.

        Returns None if vision does not detect requested piece.
        Raises connection or request errors if camera service fails.
        """
        pixel_location = self.vision.get_piece_location(piece_name)

        if pixel_location is None:
            return None

        if not isinstance(pixel_location, dict):
            raise ValueError(
                "VisionClient returned an invalid location"
            )

        if "x" not in pixel_location or "y" not in pixel_location:
            raise ValueError(
                "Vision location must contain x and y pixel coordinates"
            )

        depth_reading = self.find_depth(pixel_location)

        robot_coordinates = self.transform_to_robot_coordinates(
            pixel_location,
            depth_reading,
        )

        return {
            "piece": piece_name,
            "vision_location": pixel_location,
            "depth_reading": depth_reading,
            "robot_coordinates": robot_coordinates,
        }