"""Drawing helpers shared by the programs that produce debug videos."""


from __future__ import annotations

from typing import Sequence, Tuple

import cv2 as cv
import numpy as np


def draw_text_border(img: np.ndarray,
                     text: str,
                     position: Sequence[int],
                     scale: float = 1) -> None:
    """Draws the given text on the given image in white with a black border.

    Args:
        img: The image to draw on.
        text: The text to draw.
        position: The position (bottom-left corner) of the text.
        scale: The font scale.
    """

    position = tuple(int(c) for c in position)

    # black
    cv.putText(img,
               text,
               org=position,
               fontFace=cv.FONT_HERSHEY_SIMPLEX,
               fontScale=scale,
               color=(0,0,0),
               thickness=max(1, round(7 * scale)),
               lineType=cv.LINE_AA)

    # white
    cv.putText(img,
               text,
               org=position,
               fontFace=cv.FONT_HERSHEY_SIMPLEX,
               fontScale=scale,
               color=(255,255,255),
               thickness=max(1, round(2 * scale)),
               lineType=cv.LINE_AA)


def draw_text_lines(img: np.ndarray,
                    lines: Sequence[str],
                    origin: Tuple[int, int] = (20, 40),
                    scale: float = 1) -> None:
    """Draws some lines of text, one below the other.

    Args:
        img: The image to draw on.
        lines: The lines of text.
        origin: The position of the first line.
        scale: The font scale.
    """

    line_height = int(40 * scale)
    for i, line in enumerate(lines):
        draw_text_border(img,
                         line,
                         (origin[0], origin[1] + i * line_height),
                         scale)


def draw_cartesian_axes(img: np.ndarray, points: np.ndarray) -> None:
    """Draws the given cartesian axes into the given image.

    Args:
        img: The image on which to draw on.
        points: The list of points that compose the cartesian axes.
            The first point must be the origin of the axes.
            The other 3 points must represent the end points of the axes
            in the order (X, Y, Z).
    """

    # color of the axes
    AXES_COLORS = [
        (0,0,255),      # X: red
        (0,255,0),      # Y: green
        (255,0,0),      # Z: blue
    ]

    # origin as int
    origin = points[0].astype(np.int32)

    # draw the 3 axes
    for point, color in zip(points[1:], AXES_COLORS):
        cv.line(img, origin, point.astype(np.int32), color, 3)


def draw_concave_corners(img: np.ndarray,
                         true_corners: np.ndarray,
                         proj_corners: np.ndarray) -> None:
    """Draws the given concave corners (real and projected)
    into the given image.

    Args:
        img: The image on which to draw on.
        true_corners: The list of true (detected) corners.
        proj_corners: The list of projected corners.
    """

    for true_corner, proj_corner in zip(true_corners, proj_corners):
        # draw a circle on the true corner (green)
        cv.circle(img, true_corner.astype(np.int32), 4, (0,255,0), -1)
        # draw a circle on the projected corner (red)
        cv.circle(img, proj_corner.astype(np.int32), 4, (0,0,255), -1)


def draw_box(img: np.ndarray,
             vertices: np.ndarray,
             color: Tuple[int, int, int] = (0,0,255),
             thickness: int = 3) -> None:
    """Draws a box (e.g. a cube) given its 8 projected vertices.

    Args:
        img: The image on which to draw on.
        vertices: The list of vertices that compose the box.
            The first 4 must represent the contour of the lower base.
            The last 4 must represent the contour of the upper base.
        color: The color of the edges.
        thickness: The thickness of the edges.
    """

    vertices = vertices.astype(np.int32)

    # draw lower base
    cv.drawContours(img, [vertices[:4]], -1, color, thickness)
    # draw upper base
    cv.drawContours(img, [vertices[4:]], -1, color, thickness)
    # draw pillars
    # iterate through the pairs of corresponding vertices
    for i, j in zip(range(4), range(4,8)):
        cv.line(img, vertices[i], vertices[j], color, thickness)


def box_vertices(box_min: Sequence[float],
                 box_max: Sequence[float]) -> np.ndarray:
    """Generates the 8 vertices of an axis-aligned box.

    Args:
        box_min: The minimum corner (x, y, z) of the box.
        box_max: The maximum corner (x, y, z) of the box.

    Returns:
        The 8 vertices of the box, shape (8, 3). The first four elements
        represent the contour of the lower base of the box, and the other
        four represent the contour of the upper base.
    """

    (x0, y0, z0), (x1, y1, z1) = box_min, box_max
    return np.array([
        # lower base
        [x1, y1, z0], [x0, y1, z0], [x0, y0, z0], [x1, y0, z0],
        # upper base
        [x1, y1, z1], [x0, y1, z1], [x0, y0, z1], [x1, y0, z1],
    ], dtype=np.float32)


def cartesian_axes_coords(size: float) -> np.ndarray:
    """Generates the coordinates the cartesian axes.

    Args:
        size: The size of the cartesian axes.

    Returns:
        The coordinates of the cartesian axes (O, X, Y, Z).
    """

    return np.array([
        [0, 0, 0],          # origin
        [size, 0, 0],       # X
        [0, size, 0],       # Y
        [0, 0, size],       # Z
    ],
    dtype=np.float32)
