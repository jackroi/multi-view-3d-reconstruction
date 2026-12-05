"""Augmented reality.

Uses the camera pose, estimated from the marker for each frame, to draw
virtual objects on top of the rotating object, like in classical
augmented reality applications:
    - a virtual cube placed on top of the object (optionally hidden
      where it lies behind the object, using its silhouette);
    - the cartesian axes of the marker reference frame;
    - the marks of the marker, re-projected on the turntable and on a
      virtual ring above the object;
    - the detected and re-projected concave corners of the marks.
"""


from __future__ import annotations

import sys
from typing import Callable, List, Optional, Union

import cv2 as cv
import numpy as np

from mv3d import marker
from mv3d.camera import Camera, Undistorter
from mv3d.detection import MarkerTable, MarkerTracker
from mv3d.drawing import (VideoOutput, box_vertices, cartesian_axes_coords,
                          draw_box, draw_cartesian_axes, draw_concave_corners)
from mv3d.fileio import iter_frames, open_video, video_info
from mv3d.pose import PoseEstimationMethod, estimate_pose, mae, rmse
from mv3d.segmentation import segment_frames


# constants
CUBE_SIZE = 120
CUBE_LOWER_BASE_HEIGHT = 75
CARTESIAN_AXIS_SIZE = 35
MARKS_HEIGHTS = [0, 210]


def render_video(pose_estimation_method: PoseEstimationMethod,
                 input_path: str,
                 output_path: str,
                 camera: Camera,
                 markers: Union[MarkerTable, MarkerTracker],
                 silhouettes: Optional[Callable] = None,
                 output_fps: Optional[float] = None,
                 rotation: int = 0) -> None:
    """Estimates the camera pose and draws augmented reality objects
    onto the video.

    The function carries out the following steps:
    1. Computes the camera pose (R, T) with respect to the marker,
        for each frame of the input video, using the selected approach
        (solvePnP, or factorizing the homography).
    2. Uses the pose to draw virtual objects on top of the rotating
        object, like in classical augmented reality applications.

    Args:
        pose_estimation_method: The camera pose estimation method.
            See PoseEstimationMethod enum documentation.
        input_path: The path of the video to draw on.
        output_path: The path where to store the output video.
        camera: The camera parameters.
        markers: The source of the marks' coordinates: either a table
            loaded from a csv file, or a tracker that detects them
            on the fly.
        silhouettes: Optional callable that returns the silhouette
            (binary mask) of the given frame. If provided, the parts
            of the cube that lie behind the object are hidden.
        output_fps: The fps of the output video (None: same as input).
        rotation: The clockwise rotation (degrees) of the output video.
    """

    # get 3D coordinates of the points to project on the image
    marks_coords = marker.marks_coords(MARKS_HEIGHTS).reshape((-1,3))
    cartesian_axes_coords_ = cartesian_axes_coords(CARTESIAN_AXIS_SIZE)
    # if segmentation info provided, generate also points lying on the
    # edges of the cube, instead of just the 8 vertices
    cube_coords = \
        generate_cube_coords(CUBE_SIZE,
                             CUBE_LOWER_BASE_HEIGHT,
                             generate_edge_points=silhouettes is not None)

    # open the video contained in input_path
    cap = open_video(input_path)
    video_width, video_height, fps, _ = video_info(cap)

    # create the output video
    out = VideoOutput(output_path,
                      output_fps or fps,
                      (video_width, video_height),
                      rotation)

    # sum of RMSEs and MAEs after the i-th frame
    # to compute the average at the end
    rmse_sum = 0
    mae_sum = 0
    pose_count = 0

    # compute the maps for cv.remap (undistort)
    # compute them just one time, since they are
    # constant for all the video frames
    undistort = Undistorter(camera, (video_width, video_height))

    # frames, and their segmentation (if provided)
    if silhouettes is not None:
        frames = segment_frames(iter_frames(cap), silhouettes)
    else:
        frames = ((frame, None) for frame in iter_frames(cap))

    # process all the frames of the video
    for frame_count, (frame, frame_seg) in enumerate(frames):
        # get the 2D and 3D coordinates of the concave corner of the marks
        # at the current frame
        concave_corners_2d, concave_corners_3d = \
            markers.points(frame_count, frame)

        # the segmentation video ended
        if silhouettes is not None and frame_seg is None:
            break

        # estimate camera pose (using the specified method)
        # (None if less than 6 marks have been detected)
        pose = estimate_pose(pose_estimation_method,
                             concave_corners_3d,
                             concave_corners_2d,
                             camera)

        # skip frame if the pose cannot be estimated
        if pose is None:
            # write unmodified frame to output video
            out.write(frame)
            continue

        # undistort the current frame, using the mappings previously calculated
        # equivalent to: frame = cv.undistort(frame, K, distortion)
        # performance optimization: avoid recalculating mappings for each frame
        frame = undistort.image(frame)

        # if segmentation provided
        if frame_seg is not None:
            # undistort also the segmentation frame
            frame_seg = undistort.image(frame_seg, cv.INTER_NEAREST)

        # define a function that performs the projection
        # with the fixed camera parameters and pose
        def project(points_3d: np.ndarray) -> np.ndarray:
            """Projects the given 3D points into the undistorted image.

            Args:
                points_3d: The list of 3D points to project.

            Returns:
                The 2D projection of the input points.
            """

            proj, _ = cv.projectPoints(points_3d,
                                       pose.rvec,
                                       pose.tvec,
                                       camera.matrix,
                                       distCoeffs=None)
            return proj.reshape((-1,2))


        # project marks and draw them
        proj = project(marks_coords)
        draw_marks(frame, proj)

        # project cartesian axes and draw them
        proj = project(cartesian_axes_coords_)
        draw_cartesian_axes(frame, proj)

        # project cube and draw it
        proj = project(cube_coords)
        # if segmentation provided
        if frame_seg is not None:
            # filter out the non visible points
            visible_pts_proj = visible_points(cube_coords,
                                              proj,
                                              concave_corners_3d,
                                              concave_corners_2d,
                                              frame_seg)
            # draw visible points
            draw_points(frame, visible_pts_proj)
        else:
            # draw the whole cube
            draw_box(frame, proj)

        # project detected concave corners
        proj = project(concave_corners_3d)
        # undistort the detected 2D coordinates of the concave corners
        # so they match with the undistorted image
        # since the concave corner detection was performed
        # in the distorted image
        concave_corners_2d = undistort.points(concave_corners_2d)
        # add the current frame RMSE and MAE (to calculate the average)
        rmse_sum += rmse(concave_corners_2d, proj)
        mae_sum += mae(concave_corners_2d, proj)
        pose_count += 1
        # draw the concave corners (both detected and projected ones)
        draw_concave_corners(frame, concave_corners_2d, proj)

        # write resulting image to output video
        out.write(frame)

    out.release()

    # print re-projection error statistics (average RMSE and average MAE)
    if pose_count > 0:
        print('Re-projection error stats:')
        print(f'\tAverage RMSE:\t{rmse_sum / pose_count:.4f} px')
        print(f'\tAverage MAE:\t{mae_sum / pose_count:.4f} px')
        print()
    else:
        print('No frame with enough detected marks', file=sys.stderr)


# note that `my_project_points` has been implemented but it's not used,
# since there is an equivalent openCV version `projectPoints`
# (see also `pose.project_points`, used by the space carving)
def my_project_points(points_3d: np.ndarray,
                      rvec: np.ndarray,
                      tvec: np.ndarray,
                      camera_matrix: np.ndarray,
                      distortion_coeffs: Optional[np.ndarray]) -> np.ndarray:
    """Projects 3D points to an image plane.

    Eventually distort back the points, by providing the
    distortion coefficients.

    Args:
        points_3d: The array of object points expressed wrt. the world
            coordinate frame.
        rvec: The rotation vector (Rodrigues representation) that,
            together with tvec, performs a change of basis from
            world to camera coordinate system.
        tvec: The translation vector (see above).
        camera_matrix: The camera intrinsic parameters matrix.
        distortion_coeffs: The distortion coefficients.

    Returns:
        The projection of the given points expressied wrt. the camera
        coordinate system.
    """

    # obtain rotation matrix from Rodrigues rotation vector
    R = cv.Rodrigues(rvec)[0]
    # concatenate rotation matrix and translation vector
    R_t = np.concatenate((R, tvec), axis=-1)
    # compute the projection matrix
    P = camera_matrix @ R_t
    # convert 3D points from Euclidean to homogeneous space
    # (3D projective space)
    points_4d = cv.convertPointsToHomogeneous(points_3d).reshape((-1,4))
    # compute the projection
    proj = (P @ points_4d.T).T
    # convert projected points from homogeneous (2D projective space)
    # to Euclidean space (2D space, camera coordinate system)
    proj = cv.convertPointsFromHomogeneous(proj).reshape((-1,2))

    # if distortion coefficients provided
    if distortion_coeffs is not None:
        # approximately distort back the projected points
        # by using the opposite of the distortion coefficents
        # (pass parameter P, otherwise the output will contain
        # normalized point coordinates)
        proj = cv.undistortPoints(proj,
                                  camera_matrix,
                                  -distortion_coeffs,
                                  R=None,
                                  P=camera_matrix)

    return proj


def draw_marks(img: np.ndarray, marks: np.ndarray) -> None:
    """Draws the given marks into the given image.

    Args:
        img: The image on which to draw on.
        marks: The list of points that compose the marks.
            The number of points must be a multiple of 5.
            The points must be sorted in a way that, taken
            5 by 5, they form a contour.
    """

    # reshape marks to match the shape expected by drawContours
    marks = marks.reshape((-1,5,1,2)).astype(np.int32)
    # draw all the marks
    cv.drawContours(img, list(marks), -1, (242,239,22), 2)


def draw_points(img: np.ndarray, points: np.ndarray) -> None:
    """Draws the given points into the given image.

    Args:
        img: The image on which to draw on.
        points: The list of points to draw.
    """

    # iterate through all points
    for point in points:
        point = point.astype(np.int32)
        # draw point as a rectangle (square) of 5 (2+2+1) pixels
        cv.rectangle(img, point-2, point+2, (0,0,255), -1)


def visible_points(points_3d: np.ndarray,
                   proj_points_2d: np.ndarray,
                   concave_corners_3d: np.ndarray,
                   concave_corners_2d: np.ndarray,
                   frame_seg: np.ndarray) -> np.ndarray:
    """Filter out the points that are not visible from the point
    of view of the camera.

    Outline of the algorithm:
    1. Find a concave corner close (the closest) to the camera, using the
        2D coordinates. The camera position is approximated
        by the center pixel of the bottom of the image.

    2. Get the corresponding 3D point (in the marker reference system),
        and set its height (Z coord) to a zone close to the center
        of the cube to be rendered. This is our "reference point".

    3. Compute the distances between the reference point and all
        the points to be filtered.

    4. The visible points are the one that either are sufficiently close to
        the reference point or that are projected over the background.

    Args:
        points_3d: The 3D coordinates of the points.
        proj_points_2d: The 2D coordinates of the points.
        concave_corners_3d: The 3D coordinates of the concave corners.
        concave_corners_2d: The 2D coordinates of the concave corners.
        frame_seg: The segmentation frame, that contains 0 for background
            and 255 for foreground.

    Returns:
        The visible points from the point of view of the camera.
    """

    # threshold to determine if a 3D point is close or far from the camera
    DISTANCE_THRESHOLD = 105
    # approximated 2D camera position
    APPROX_CAMERA_POSITION_2D = np.array([1920, 1080/2])
    # point height (around the center of the cube)
    HEIGHT = 140

    # approximated distances of the concave corners from the camera
    distances = np.linalg.norm(concave_corners_2d - APPROX_CAMERA_POSITION_2D,
                               axis=1)
    # get the index of the closest concave corner
    closer_idx = np.argmin(distances)
    # get the 3D coords (wrt. the marker reference system) of the closest point
    closer_3d = concave_corners_3d[closer_idx].copy()
    # alter the height (Z coord) of the point, putting it near to the center
    closer_3d[2] = HEIGHT
    # compute the distances from the 3D reference point
    # and the points to be filtered
    distances = np.linalg.norm(points_3d - closer_3d, axis=1)

    # transform points' coordinates to int
    proj_points_2d = proj_points_2d.astype(np.int32)

    # discard the points projected outside the image
    height, width = frame_seg.shape[:2]
    inside = ((proj_points_2d[:,0] >= 0) & (proj_points_2d[:,0] < width)
              & (proj_points_2d[:,1] >= 0) & (proj_points_2d[:,1] < height))
    proj_points_2d = proj_points_2d[inside]
    distances = distances[inside]

    # a point is visible if it is either sufficiently close to the camera
    # or if it projected over the background
    return proj_points_2d[
        # point is close to the camera
        (distances < DISTANCE_THRESHOLD)
        # (or) point is projected over the background
        | (frame_seg[proj_points_2d[:,1],proj_points_2d[:,0]] < 127)
    ]


def generate_cube_coords(size: float,
                         lower_base_height: float,
                         generate_edge_points: bool = False) -> np.ndarray:
    """Generates the coordinates of the vertices of the cube.

    Args:
        size: The size of the edges of the cube.
        lower_base_height: Z coordinate of the lower base of the cube.
        generate_edge_points: Whether to generate some points
            lying on the edges of the cube, or just the 8 vertices.

    Returns:
        If `generate_edge_points` is False, the coordinates of the
        vertices of the cube, where the first four elements represent
        the contour of the lower base of the cube, and the other four
        represent the contour of the upper base.
        Otherwise, if `generate_edge_points` is True, the vertices and
        also several points that lies on the edges of the cube.
    """

    # coordinates of cube of size `size` (just the 8 vertices)
    simple_cube = box_vertices((-size/2, -size/2, lower_base_height),
                               (size/2, size/2, lower_base_height + size))

    if not generate_edge_points:
        return simple_cube

    # number of points connecting two consecutive vertices
    COUNT = 200

    # full cube that will contain all the points (initally just the vertices)
    full_cube = list(simple_cube)

    # go through the pairs of corresponding vertices
    # of the lower and upper base of the cube
    for i, j in zip(range(4), range(4,8)):
        # points connecting vertices of the 2 bases (pillars)
        full_cube.extend(points_line(simple_cube[i],
                                     simple_cube[j],
                                     COUNT))
        # points connecting consecutive vertices of the lower base
        full_cube.extend(points_line(simple_cube[i],
                                     simple_cube[(i+1)%4],
                                     COUNT))
        # points connecting consecutive vertices of the upper base
        full_cube.extend(points_line(simple_cube[j],
                                     simple_cube[4+(j+1)%4],
                                     COUNT))

    return np.array(full_cube, dtype=np.float32)


def points_line(point_1: np.ndarray,
                point_2: np.ndarray,
                count: int) -> List[np.ndarray]:
    """Genetates coordinates of points between the given points.

    Args:
        point_1: The first point.
        point_2: The second point.
        count: The number of points to generate.
    """

    # list of generated points
    points = []

    # transform the given points to numpy arrays
    point_1 = np.array(point_1, dtype=np.float32)
    point_2 = np.array(point_2, dtype=np.float32)

    # compute the direction vector
    direction = point_2 - point_1

    for i in range(1, count + 1):
        # compute the step length
        step = i / (count + 1)
        # generate a new point going in the computed direction
        point = point_1 + direction * step
        # add the point to the list of points
        points.append(point)

    return points
