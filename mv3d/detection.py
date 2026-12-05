"""Marker detection.

Detects the marks of the circular marker placed on the rotating turntable,
reads their ids, and provides the 2D-3D correspondences of their concave
corners (point A), used to estimate the camera pose.

The marks are found from scratch (thresholding + `findContours` +
`approxPolyDP`) once every few frames, and tracked with Lucas-Kanade
optical flow in the frames in between, exploiting the similarity
between subsequent frames to speed up the process.

Main components:
    - `MarkerTracker`: detects/tracks the marks frame by frame.
    - `MarkerTable`: the detected marks loaded from a csv file.
    - `detect_marker`: produces the debug video and the csv file.
    - `draw_csv`: draws the content of a csv file into a video.
"""


from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2 as cv
import numpy as np

from mv3d import marker
from mv3d.drawing import VideoOutput, draw_text_border
from mv3d.fileio import InputError, iter_frames, open_video, video_info


# ROI (region of interest) (x,y) containing the visible part of the marker
ROI_START = (1155,25)
ROI_END = (1570,1050)

# header of the csv files containing the detected marks
CSV_HEADER = "FRAME,MARK_ID,Px,Py,X,Y,Z"


@dataclass
class MarkDetection:
    """The marks detected in a single frame.

    Note that the i-th element of `polygons`, `ids` and `concave_indexes`
    is about the same mark.
    """

    polygons: np.ndarray
    """The coordinates of the 5 vertices of each mark, shape (n,5,2)."""

    ids: np.ndarray
    """The id of each mark, shape (n,)."""

    concave_indexes: List[int]
    """The index (in the range [0,4]) of the concave corner of each mark."""

    prev_polygons: Optional[np.ndarray] = None
    """The polygons of the previous frame, if the current ones have been
    computed through optical flow, None otherwise."""


    def concave_corners(self) -> np.ndarray:
        """Returns the pixel coordinates of the concave corners, shape (n,2)."""

        return np.array([ poly[idx]
                          for poly, idx in zip(self.polygons,
                                               self.concave_indexes) ],
                        dtype=np.float64).reshape((-1, 2))


    def correspondences(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Returns the 2D-3D correspondences of the concave corners.

        Marks with an invalid id (clearly wrong reading) are discarded.
        Marks with a duplicated id are discarded too, since at least
        one of them has been read wrong, and it is not possible to know
        which one.

        Returns:
            A tuple (ids, points_2d, points_3d) where `points_2d` are the
            pixel coordinates of the concave corners, and `points_3d` are
            their coordinates in the marker reference system.
        """

        # discard invalid and duplicated ids
        unique_ids, counts = np.unique(self.ids, return_counts=True)
        duplicated = unique_ids[counts > 1]
        valid = (self.ids < marker.NUM_MARKS) & ~np.isin(self.ids, duplicated)
        ids = self.ids[valid]
        points_2d = self.concave_corners()[valid]
        points_3d = marker.concave_corners_coords()[ids]
        return ids, points_2d, points_3d


class MarkerTracker:
    """Detects the marks frame by frame, as the frames of a video
    are processed in order."""

    def __init__(self,
                 optical_flow_frames: int = 5,
                 corner_sub_pix_window: int = 3):
        """Creates the tracker.

        Args:
            optical_flow_frames: The number of frames before recalculating
                points from scratch. In the frames in between, the points
                are tracked with optical flow. 1 disables optical flow.
            corner_sub_pix_window: The winSize argument of the
                `cornerSubPix` function. If it is 0, `cornerSubPix`
                is not used.
        """

        self.optical_flow_frames = max(1, optical_flow_frames)
        self.corner_sub_pix_window = corner_sub_pix_window
        self.frame_count = 0
        self.prev_frame = None
        self.prev_marks = None


    def detect(self, frame: np.ndarray) -> MarkDetection:
        """Detects the marks in the next frame of the video.

        Args:
            frame: The next frame of the video.

        Returns:
            The marks detected in the frame.
        """

        # check if it is time to recalculate the points
        # (once every `optical_flow_frames` frames, or if there is
        # nothing to track)
        recalculate_points = (self.frame_count % self.optical_flow_frames == 0
                              or self.prev_marks is None
                              or len(self.prev_marks) == 0)

        # get the position, id, and concave corner of each visible mark
        polygons, ids, concave_indexes = \
            recognize_marks(frame,
                            self.prev_frame,
                            self.prev_marks,
                            recalculate_points,
                            self.corner_sub_pix_window)

        detection = MarkDetection(
            polygons,
            ids,
            concave_indexes,
            prev_polygons=None if recalculate_points else self.prev_marks
        )

        # keep track of frame count, previous frame and marks
        # (for optical flow)
        self.frame_count += 1
        self.prev_frame = frame
        self.prev_marks = polygons

        return detection


    def points(self,
               frame_index: int,
               frame: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Returns the 2D-3D correspondences of the next frame.

        Same interface of `MarkerTable.points`, so that the two classes
        can be used interchangeably. Frames must be provided in order.

        Args:
            frame_index: The index of the frame (unused).
            frame: The frame.

        Returns:
            A pair (points_2d, points_3d) with the pixel coordinates and the
            marker coordinates of the concave corners.
        """

        _, points_2d, points_3d = self.detect(frame).correspondences()
        return points_2d, points_3d


class MarkerTable:
    """The detected marks of a whole video, loaded from a csv file."""

    def __init__(self, csv_path: str):
        """Loads the csv file produced by `detect_marker`.

        The csv is expected to have the following columns:
        FRAME, MARK_ID, Px, Py, X, Y, Z.

        Args:
            csv_path: The path of the csv file.

        Raises:
            InputError: If the file cannot be read.
        """

        try:
            table = np.genfromtxt(csv_path, delimiter=',', skip_header=1)
        except OSError:
            raise InputError(f"csv file `{csv_path}` not found")

        self.table = table.reshape((-1, 7))


    def points(self,
               frame_index: int,
               frame: Optional[np.ndarray] = None
               ) -> Tuple[np.ndarray, np.ndarray]:
        """Returns the 2D-3D correspondences of the given frame.

        Args:
            frame_index: The index of the frame.
            frame: The frame (unused).

        Returns:
            A pair (points_2d, points_3d) with the pixel coordinates and the
            marker coordinates of the concave corners.
        """

        rows = self.table[self.table[:,0] == frame_index]
        # (contiguous copies, as required by OpenCV)
        return (np.ascontiguousarray(rows[:, 2:4]),
                np.ascontiguousarray(rows[:, 4:7]))


    def ids(self, frame_index: int) -> np.ndarray:
        """Returns the ids of the marks detected in the given frame."""

        return self.table[self.table[:,0] == frame_index, 1].astype(np.int32)


def detect_marker(input_path: str,
                  output_path: str,
                  output_csv_path: str,
                  output_fps: Optional[float],
                  optical_flow_frames: int,
                  corner_sub_pix_window: int,
                  rotation: int = 0) -> None:
    """Detects the marker, and produces a video with debug
    informations, and a csv file with the coordinates of the marks
    in the image reference system and in the marker's one for each frame.

    The debug informations contained in the video are the following:
        - Contour of each mark
        - Corners of each mark
        - Concave corner of each mark
        - Optical flow arrows for each point

    The output csv file contains the following informations:
        - Frame number
        - Mark id
        - X pixel coordinate of the concave corner
        - Y pixel coordinate of the concave corner
        - X coordinate in the marker reference system
        - Y coordinate in the marker reference system
        - Z coordinate in the marker reference system

    Args:
        input_path: The path of the video to analyze.
        output_path: The path where to store the debug video.
        output_csv_path: The path where to store the csv table.
        output_fps: The fps of the debug video (None: same as input).
        optical_flow_frames: The number of frames before recalculating points.
        corner_sub_pix_window: The winSize argument of the
            `cornerSubPix` function. If it is 0, `cornerSubPix` is not used.
        rotation: The clockwise rotation (degrees) of the debug video.
    """

    # open the video contained in `input_path`
    cap = open_video(input_path)
    width, height, fps, _ = video_info(cap)

    # create the debug video
    out = VideoOutput(output_path, output_fps or fps, (width, height), rotation)

    tracker = MarkerTracker(optical_flow_frames, corner_sub_pix_window)

    # output (csv) table
    output_table = []

    # process all the frames of the video
    for frame_count, frame in enumerate(iter_frames(cap)):
        # get the position, id, and concave corner of each visible mark
        detection = tracker.detect(frame)

        # draw marks' debug informations into the input video
        img = frame.copy()
        labels = []
        draw_marks(img,
                   detection.polygons,
                   detection.ids,
                   detection.concave_indexes,
                   labels)
        if detection.prev_polygons is not None:
            # when optical flow used, draw arrows from previous to new point
            draw_optical_flow_arrows(img,
                                     detection.prev_polygons
                                              .reshape((-1, 2))
                                              .astype(np.int32),
                                     detection.polygons
                                              .reshape((-1, 2))
                                              .astype(np.int32))

        # write resulting image to output video
        out.write(img, labels=labels)

        # update (csv) table with information about each recognized mark
        # (marks with clearly wrong or duplicated ids are discarded)
        ids, points_2d, points_3d = detection.correspondences()
        for mark_id, point_2d, point_3d in zip(ids, points_2d, points_3d):
            # new row of the (csv) table
            output_table.append([frame_count,       # FRAME
                                 mark_id,           # MARK_ID
                                 *point_2d,         # Px, Py
                                 *point_3d])        # X, Y, Z

    out.release()

    # sort the (csv) table
    output_table.sort()

    # save table to csv file
    np.savetxt(output_csv_path,
               np.array(output_table).reshape((-1, 7)),
               delimiter=',',
               fmt="%d,%d,%.1f,%.1f,%.1f,%.1f,%.1f",
               header=CSV_HEADER,
               comments="")


def recognize_marks(frame: np.ndarray,
                    prev_frame: Optional[np.ndarray],
                    prev_marks: Optional[np.ndarray],
                    recalculate_points: bool = True,
                    corner_sub_pix_window: int = 3
                    ) -> Tuple[np.ndarray, np.ndarray, List[int]]:
    """Detects the position of the marks in the current frame.

    Depending on `recalculate_points` it uses:
        - findContours (when it is True) on the thresholded version
          of the current frame; or,
        - calcOpticalFlowPyrLK (when it is False) using also the information
          from the previous frame.

    Args:
        frame: The frame to analyze.
        prev_frame: The previous frame, can be `None`
            if `recalculate_points` is True.
        prev_marks: The previous marks (shape (-1,5,2)), can be `None`
            if `recalculate_points` is True.
        recalculate_points: Whether to recalculate points using `findContours`,
            or to use `calcOpticalFlowPyrLK` to infer the new positions.
        corner_sub_pix_window: The winSize argument of the
            `cornerSubPix` function. If it is 0, `cornerSubPix` is not used.

    Returns:
        A tuple of three list of same size:
            - The coordinates of the marks in the current frame
              (shape (-1,5,2));
            - The list of mark ids;
            - The index of the concave corner for each mark.
        Note that the i-th element of each of these lists is about
        the same mark.
    """

    # frame to grayscale
    frame_gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)

    # threshold frame
    # threshold=140 favours black pixels
    _, threshold = cv.threshold(frame_gray, 140, 255, cv.THRESH_BINARY)

    if recalculate_points:
        # calculate marks' coordinates from scratch using `findContours`

        # find contours only in a certain ROI
        contours, _ = cv.findContours(threshold[ROI_START[1]:ROI_END[1],
                                                ROI_START[0]:ROI_END[0]],
                                      cv.RETR_LIST,
                                      cv.CHAIN_APPROX_SIMPLE,
                                      offset=ROI_START)

        # approximate the contour of each mark with just few points
        # epsilon=4.3 chosen so that the number of vertices is often 5
        polygons = ( cv.approxPolyDP(contour, 4.3, True).reshape((-1,2))
                     for contour in contours )

    else:
        # calculate marks' coordinates from the previous coordinates,
        # using optical flow

        # previous frame to grayscale
        prev_frame_gray = cv.cvtColor(prev_frame, cv.COLOR_BGR2GRAY)

        # reshape list of marks into a list of points,
        # for `calcOpticalFlowPyrLK`
        prev_points = prev_marks.reshape((-1,2)).astype(np.float32)

        # offset the points to make them aligned with the ROI
        prev_points = prev_points - np.array(ROI_START, dtype=np.float32)

        # run optical flow only on a certain ROI
        criteria = (cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT, 50, 0.01)
        new_points, _, _ = \
            cv.calcOpticalFlowPyrLK(prev_frame_gray[ROI_START[1]:ROI_END[1],
                                                    ROI_START[0]:ROI_END[0]],
                                    frame_gray[ROI_START[1]:ROI_END[1],
                                               ROI_START[0]:ROI_END[0]],
                                    prev_points,
                                    None,
                                    winSize=(15, 15),
                                    maxLevel=1,
                                    criteria=criteria)

        # offset the points back to the image coordinates
        new_points = new_points + np.array(ROI_START, dtype=np.float32)

        # reshape back the points into a list of polygons of 5 vertices
        polygons = new_points.reshape((-1,5,2))

    # here `polygons` is expected to be a list of polygons of an unspecified
    # number of vertices. In particular if coming from the `findContours`
    # branch, the number of vertices is often 5 but not always (for example
    # because of "imprecise" approximation of `approxPolyDP`, or for
    # polygons coming from elements in the image that are not the marks).
    # Instead, if coming from the `calcOpticalFlowPyrLK` branch, the number of
    # vertices will always be 5.

    # filter out polygons that are not valid
    # based on number of vertices, area, and shape
    polygons = list(filter(valid_mark, polygons))
    polygons = np.array(polygons, dtype=np.float32).reshape((-1,5,2))

    # no marks found
    if len(polygons) == 0:
        return polygons, np.zeros(0, dtype=np.int32), []

    # calculate the index of the concave corner for each mark
    # each index is a number in the range [0,4]
    concave_corner_indexes = [ concave_corner_index(poly)[1]
                               for poly in polygons ]

    if corner_sub_pix_window > 0:
        # use `cornerSubPix`

        # get concave corners coordinates
        concave_corners = np.array([ poly[idx]
                                     for poly, idx
                                     in zip(polygons, concave_corner_indexes) ],
                                   dtype=np.float32)

        # refine corners (using the given window size)
        # the refinement is performed on the grayscale frame, that (unlike
        # the thresholded one) contains the sub-pixel information
        winSize=(corner_sub_pix_window,corner_sub_pix_window)
        criteria = (cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT, 40, 0.001)
        concave_corners = cv.cornerSubPix(frame_gray,
                                          concave_corners,
                                          winSize=winSize,
                                          zeroZone=(-1,-1),
                                          criteria=criteria)

        # overwrite previous concave corners, with the refined ones
        for poly, idx, concave_corner in zip(polygons,
                                             concave_corner_indexes,
                                             concave_corners):
            poly[idx] = concave_corner

    # read mark ids
    mark_id_list = get_mark_id_list(frame_gray, polygons)

    return polygons, mark_id_list, concave_corner_indexes


def valid_area(poly: np.ndarray) -> bool:
    """Checks if the area of the polygon is reasonable.

    Args:
        poly: The polygon to which to check the area.

    Returns:
        True if the area is reasonable, False otherwise.
    """

    return 1500 < cv.contourArea(poly) < 6700


def valid_shape(poly: np.ndarray) -> bool:
    """Checks if the shape of the polygon is reasonable,
    that is it contains exactly a concave corner.

    Args:
        poly: The polygon to which to check the shape.

    Returns:
        True if the shape is reasonable, False otherwise.
    """

    # check if the polygon has exactly one concave corner
    concave_corner_found, _ = concave_corner_index(poly)
    return concave_corner_found


def valid_mark(mark_polygon: np.ndarray) -> bool:
    """Checks if the mark is reasonable.

    The following checks are performed:
        - Number of vertices equals to 5;
        - Reasonable area;
        - Reasonable shape.

    Args:
        mark_polygon: The polygon to check.

    Returns:
        True if the polygon is reasonable, False otherwise.
    """

    return (
        len(mark_polygon) == 5
        and valid_area(mark_polygon)
        and valid_shape(mark_polygon)
    )


def get_mark_id_list(frame_gray: np.ndarray, marks: np.ndarray) -> np.ndarray:
    """Gets the list of ids of the given marks.

    Args:
        frame_gray: The grayscale image from which to calculate the ids.
        marks: The list of marks for which to calculate the ids.
            Each mark must have 5 vertices.

    Returns:
        The list of mark ids.
    """

    # read the mark id for each mark
    mark_id_list = ( read_mark_id(frame_gray, mark)
                     for mark in marks )
    return np.fromiter(mark_id_list, dtype=np.int32, count=len(marks))


def read_mark_id(frame_gray: np.ndarray, mark: np.ndarray) -> int:
    """Reads the mark id of the given mark using the given frame.

    Args:
        frame_gray: The grayscale image from which to calculate the id.
        mark: The mark for which to calculate the id. Must have 5 vertices.

    Returns:
        The mark id.
    """

    # get the concave corner, and the 2 opposite corners
    _, concave_corner_idx = concave_corner_index(mark)
    base_corner_1_idx, base_corner_2_idx = \
        base_corner_indexes(concave_corner_idx)

    concave = mark[concave_corner_idx]
    base_1 = mark[base_corner_1_idx]
    base_2 = mark[base_corner_2_idx]

    # calculate the point in between the 2 corners opposite to the concave one
    base_mid_point = 0.5 * base_1 + 0.5 * base_2

    # direction vector, on which the circles that encodes the id lie
    direction = base_mid_point - concave

    # read the value of each of the 5 circles (black dot = 1)
    # and calculate the id (d1 is the least significant bit)
    value = 0
    for bit, fraction in enumerate(marker.DOTS_FRACTIONS):
        # coordinates of the circle
        dot = concave + fraction * direction
        # read the value of the circle
        if frame_gray[int(dot[1]), int(dot[0])] < 127:
            value += 1 << bit

    return value


def angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Calculates the angle between three points.

    It always returns the smallest angle, but depending on the
    order of the points, it may be positive or negative.

    Args:
        a: The first point.
        b: The second point. The angle is on this point.
        c: The third point.

    Returns:
        The angle between the three points, in degrees.
        The range of the output is (-180, 0) or (0, +180).
    """

    # vectors between a and b, and between b and c
    ab = b - a
    cb = b - c

    # dot product
    dot = np.dot(ab, cb)

    # cross product calculated manually since numpy version is much slower
    # cross = np.cross(ab, cb)
    cross = (ab[0] * cb[1] - ab[1] * cb[0])

    # result is in radians
    alpha = math.atan2(cross, dot)

    # return angle in degrees
    return alpha * 180.0 / math.pi


def polygon_angles(poly: np.ndarray) -> List[float]:
    """Calculates all the angles of the given polygon.

    Args:
        poly: The polygon for which to calculate the angles.

    Returns:
        The list of angles for each of the corners of the given polygon.
    """

    # determine the number of vertices of the polygon
    size = len(poly)

    # for each corner, calculate its angle
    angles = []
    for i in range(size):
        # extracts the 3 points to calculate the angle
        a = poly[(i-1) % size]
        b = poly[(i) % size]
        c = poly[(i+1) % size]

        # calculate angle, and add it to the list of angles
        angles.append(angle(a, b, c))

    return angles


def concave_corner_index(poly: np.ndarray) -> Tuple[bool, int]:
    """Gets the index of the concave corner of the given polygon, if any.

    Args:
        poly: The polygon for which to find the concave angle.

    Returns:
        A pair (found, index), where:
            - `found` is a boolean indicating whether the concave corner
              has been found, and it is the only one;
            - `index` is the index of the concave angle, it is valid only
              if `found` is True.
    """

    # calculate the angles of the polygon
    angles = polygon_angles(poly)

    # the concave corner is the only one that have a different
    # sign from all the other angles

    # count the positive angles
    positive_count = sum(1 for angle in angles if angle > 0)
    if positive_count == 1:
        # just one positive angle, the max is the concave corner
        return True, int(np.argmax(angles))
    elif positive_count == 4:
        # just one negative angle, the min is the concave corner
        return True, int(np.argmin(angles))
    else:
        # zero or more than one concave corner, return False
        return False, 0


def base_corner_indexes(concave_corner_index: int) -> Tuple[int, int]:
    """Calculates the indexes of the corners opposite to the concave corner.

    It is assumed that the polygon is composed by 5 vertices.

    Args:
        concave_corner_index: The index of the concave corner.

    Returns:
        A pair containing the indexes of the 2 opposite corners to
        the concave corner.
    """

    idx1 = (concave_corner_index - 2) % 5
    idx2 = (concave_corner_index + 2) % 5
    return idx1, idx2


def draw_marks(img: np.ndarray,
               marks: np.ndarray,
               mark_id_list: np.ndarray,
               concave_corner_indexes: List[int],
               labels: Optional[list] = None) -> None:
    """Draws the contour, the corners, and the mark id over each mark.

    Args:
        img: The image to draw on.
        marks: The list of marks.
        mark_id_list: The list of mark ids.
        concave_corner_indexes: The list of concave corner indexes.
        labels: If provided, the mark ids are not drawn, but appended to
            this list as pairs (text, position), to be drawn later
            (e.g. after rotating the image).
    """

    if len(marks) == 0:
        return

    # reshape marks to be compatible with drawContours
    contours = marks.reshape((-1,5,1,2)).astype(np.int32)
    # draw the marks' contour
    cv.drawContours(img, list(contours), -1, (0,255,0), 2)

    # for each mark, draw its id and the corners
    for mark, mark_id, concave_idx in zip(marks,
                                          mark_id_list,
                                          concave_corner_indexes):
        # draw mark id
        draw_mark_id(img, mark, mark_id, concave_idx, labels)

        # draw corners (use a different color for the concave one)
        for i, point in enumerate(mark):
            if i == concave_idx:
                cv.circle(img, point.astype(np.int32), 4, (0,0,255), -1)
            else:
                cv.circle(img, point.astype(np.int32), 4, (3,136,252), -1)


def draw_mark_id(img: np.ndarray,
                 mark: np.ndarray,
                 mark_id: int,
                 concave_idx: int,
                 labels: Optional[list] = None) -> None:
    """Draws the mark id over the given mark.

    Args:
        img: The image to draw on.
        mark: The mark (5 vertices).
        mark_id: The mark id.
        concave_idx: The index of the concave corner of the mark.
        labels: If provided, the id is not drawn, but appended to this
            list as a pair (text, position).
    """

    # draw the id close to one of the corners
    # that are opposite to the concave one
    position = mark[base_corner_indexes(concave_idx)[1]].astype(np.int32) + 5

    if labels is not None:
        labels.append((str(int(mark_id)), position))
        return

    # draw id in white with a black border
    draw_text_border(img, str(int(mark_id)), position)


def draw_optical_flow_arrows(img: np.ndarray,
                             prev_points: np.ndarray,
                             curr_points: np.ndarray) -> None:
    """Draws optical flow arrows, from `prev_points` pointing to `curr_points`.

    This function should be called only if `curr_points`
    have been calculated through optical flow.
    If the number of points in `prev_points` and in `curr_points` differs
    then this function will draw nothing.

    Args:
        img: The image to draw on.
        prev_points: The previous points.
        curr_points: The current points.
    """

    # do not draw arrows if the two arrays are not of the same length
    if len(prev_points) != len(curr_points): return

    # draw an arrow for each pair of points
    for prev, curr in zip(prev_points, curr_points):
        cv.arrowedLine(img, prev, curr, (0,0,0), thickness=2)


def draw_csv(input_path: str,
             output_path: str,
             csv_path: str,
             output_fps: Optional[float],
             rotation: int = 0) -> None:
    """Draws the given csv into the the given video.

    The csv is expected to have the following structure:
        - FRAME
        - MARK_ID
        - Px
        - Py
        - X
        - Y
        - Z

    Args:
        input_path: The path of the video on which to draw the csv.
        output_path: The path where to store the video.
        csv_path: The path of the csv to draw.
        output_fps: The fps of the output video (None: same as input).
        rotation: The clockwise rotation (degrees) of the output video.
    """

    # load the csv
    table = MarkerTable(csv_path)

    # open the video contained in input_path
    cap = open_video(input_path)
    width, height, fps, _ = video_info(cap)

    out = VideoOutput(output_path, output_fps or fps, (width, height), rotation)

    # process all the frames of the video
    for frame_count, frame in enumerate(iter_frames(cap)):
        # get the pixel coordinates of the concave corners, and the
        # relative mark id, for the current frame
        concave_corners, _ = table.points(frame_count)
        mark_id_list = table.ids(frame_count)

        # go through all the corners
        labels = []
        for corner, mark_id in zip(concave_corners, mark_id_list):
            # id in white with a black border (drawn after the rotation)
            labels.append((str(int(mark_id)), corner.astype(np.int32) + 5))

            # draw a circle on the corner
            cv.circle(frame, corner.astype(np.int32), 4, (0,10,255), -1)

        # write resulting image to output video
        out.write(frame, labels=labels)

    out.release()
