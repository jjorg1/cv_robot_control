import numpy as np


def order_corners(corners):
    """Order image corners as TL, TR, BR, BL (labels 1, 2, 3, 4)."""

    corners = np.asarray(corners, dtype=np.float32)

    ordered = np.zeros((4, 2), dtype=np.float32)

    sums = corners.sum(axis=1)
    differences = np.diff(corners, axis=1).flatten()

    ordered[0] = corners[np.argmin(sums)]
    ordered[2] = corners[np.argmax(sums)]
    ordered[1] = corners[np.argmin(differences)]
    ordered[3] = corners[np.argmax(differences)]

    return ordered


def order_checkerboard_points(corners, pattern_size):
    """Normalize square-grid points to image TL-to-BR row-major order."""

    columns, rows = pattern_size
    if rows != columns:
        raise ValueError("Checkerboard ordering requires a square pattern")

    points = np.asarray(corners, dtype=np.float32)
    if points.size != rows * columns * 2:
        raise ValueError("Unexpected number of checkerboard points")

    grid = points.reshape(rows, columns, 2)
    grid_corners = grid[[0, 0, -1, -1], [0, -1, -1, 0]]
    target_corners = order_corners(grid_corners)

    candidates = []
    for rotation in range(4):
        rotated = np.rot90(grid, rotation)
        candidates.extend((rotated, np.fliplr(rotated)))

    def corner_order_error(candidate):
        candidate_corners = candidate[
            [0, 0, -1, -1],
            [0, -1, -1, 0],
        ]
        return np.sum((candidate_corners - target_corners) ** 2)

    ordered_grid = min(candidates, key=corner_order_error)
    return ordered_grid.reshape(-1, 2)


def checkerboard_inner_corners(
    pattern_size,
    square_size_mm,
    board_margin_mm=0.0,
):
    """Return row-major inner-corner coordinates from the board's outer edge."""

    columns, rows = pattern_size
    if columns <= 0 or rows <= 0:
        raise ValueError("Checkerboard dimensions must be positive")
    if square_size_mm <= 0 or board_margin_mm < 0:
        raise ValueError("Square size must be positive and margin nonnegative")

    first_corner = board_margin_mm + square_size_mm
    return np.array(
        [
            [
                first_corner + column * square_size_mm,
                first_corner + row * square_size_mm,
            ]
            for row in range(rows)
            for column in range(columns)
        ],
        dtype=np.float32,
    )
