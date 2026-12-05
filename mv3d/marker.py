"""Geometry of the circular fiducial marker placed on the turntable.

The marker is composed by 24 marks distributed radially around the
center with angle increments of 15 degrees. Each mark is a black
polygon with 5 vertices (1 concave and 4 convex). In its internal area,
5 black and white dots binary encode the mark index (black dot = 1,
white dot = 0).

Coordinates of the vertices of mark 0, in the marker reference frame
(millimeters, the marker lies on the plane Z = 0):

    A   70,  0, 0      (concave corner)
    B   65,  5, 0
    C   98,  5, 0
    D   98, -5, 0
    E   65, -5, 0
    d1  75,  0, 0      (dots encoding the mark index, least significant)
    d2  79.5, 0, 0
    d3  84,  0, 0
    d4  88.5, 0, 0
    d5  93,  0, 0      (most significant)

Mark i is obtained rotating mark 0 by `i * -15` degrees around Z.
See also `data/marker.svg`.
"""


from __future__ import annotations

from typing import Sequence

import numpy as np


NUM_MARKS = 24
"""Number of marks of the marker."""

MARK_ANGLE_STEP = -15
"""Angle (degrees) between two consecutive marks."""

MARK_0 = np.array([
    [70, 0],        # A (concave corner)
    [65, 5],        # B
    [98, 5],        # C
    [98, -5],       # D
    [65, -5],       # E
], dtype=np.float64)
"""Vertices (X, Y) of the mark 0, in contour order."""

DOTS_POSITIONS = np.array([75, 79.5, 84, 88.5, 93], dtype=np.float64)
"""X coordinates of the 5 dots of mark 0 (d1 ... d5)."""

DOTS_FRACTIONS = (DOTS_POSITIONS - MARK_0[0, 0]) / (MARK_0[2, 0] - MARK_0[0, 0])
"""Position of the dots along the segment going from the concave corner A
to the midpoint of C and D, as a fraction of its length (e.g. 5/28)."""


def mark_angles() -> np.ndarray:
    """Returns the rotation angle (radians) of each mark."""

    return np.deg2rad(np.arange(NUM_MARKS) * MARK_ANGLE_STEP)


def concave_corners_coords() -> np.ndarray:
    """Calculates the 3D coordinates of the concave corner of each mark
    in the marker reference system.

    Returns:
        The list containing the 3D coordinates of the concave corner
        of each mark (in the marker reference system), shape (24, 3).
    """

    angles = mark_angles()

    # calculate x, y, z using trigonometrics
    radius = MARK_0[0, 0]
    x = np.cos(angles) * radius
    y = np.sin(angles) * radius
    z = np.zeros_like(x)

    # stack them in a vector of shape (24,3)
    return np.stack((x, y, z), axis=-1)


def marks_coords(heights: Sequence[float] = (0,)) -> np.ndarray:
    """Generates the 3D coordinates of the vertices of all the marks.

    Args:
        heights: The list of Z coordinates for the marks.
            For each height, all the 24 marks are computed.

    Returns:
        The coordinates of the vertices of each of the 24 marks, for each
        of the specified heights, shape (len(heights) * 24, 5, 3).
        The 5 vertices of each mark are sorted to form its contour.
    """

    marks = []
    for z in heights:
        for angle in mark_angles():
            # rotation matrix for a rotation of `angle` around the Z axis
            rot = np.array([
                [np.cos(angle), -np.sin(angle)],
                [np.sin(angle), np.cos(angle)],
            ])
            # rotate the vertices of mark 0
            xy = MARK_0 @ rot.T
            marks.append(np.column_stack((xy, np.full(len(xy), z))))

    return np.array(marks, dtype=np.float32)
