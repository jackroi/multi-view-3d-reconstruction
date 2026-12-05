"""Camera calibration.

Estimates the intrinsic parameters of the camera (the intrinsic matrix K
and the lens distortion coefficients, 5-parameters model) from a video
of a chessboard, without any user intervention:

1. The chessboard is searched in a set of candidate frames, evenly
   distributed among the whole video. To speed up the process,
   the search is performed on a downscaled copy of each frame, and the
   corners found are then refined with sub-pixel accuracy on the
   full resolution frame (`cornerSubPix`).
2. Among the frames where the chessboard has been found, a subset
   (by default 30 frames, at least 20) evenly distributed among the
   sequence is selected.
3. The camera is calibrated with `calibrateCamera`, using the selected
   views.
4. The detections with a large reprojection error (e.g. corners misplaced
   because of motion blur) are rejected, and the calibration is repeated
   with views selected among the remaining detections.
"""


from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import cv2 as cv
import numpy as np

from mv3d.camera import Camera, Undistorter
from mv3d.drawing import draw_text_lines
from mv3d.fileio import open_video, video_info


# minimum number of views required for the calibration
MIN_VIEWS = 20

# scale factor of the frames used to search the chessboard
DETECTION_SCALE = 0.5

# detections with a reprojection error larger than
# max(OUTLIER_MIN_ERROR, OUTLIER_FACTOR * median error) are rejected
OUTLIER_MIN_ERROR = 1.0
OUTLIER_FACTOR = 2.5


@dataclass
class CalibrationResult:
    """Result of the calibration."""

    camera: Camera
    """The estimated camera parameters."""

    rms_error: float
    """RMS reprojection error (pixels) returned by `calibrateCamera`."""

    image_size: Tuple[int, int]
    """The (width, height) of the calibration images."""

    frames: List[int]
    """The indexes of the frames used for the calibration."""

    view_errors: List[float] = field(default_factory=list)
    """The RMS reprojection error of each view (pixels)."""

    candidates: int = 0
    """Number of frames in which the chessboard has been searched."""

    detections: int = 0
    """Number of frames in which the chessboard has been found."""


    def metadata(self) -> dict:
        """Returns the information to store together with the camera
        parameters."""

        return {
            "image_size": list(self.image_size),
            "rms_reprojection_error": self.rms_error,
            "calibration_frames": self.frames,
        }


def chessboard_points(pattern_size: Tuple[int, int],
                      square_size: float) -> np.ndarray:
    """Generates the 3D coordinates of the inner corners of the chessboard.

    The chessboard lies on the plane Z = 0, and the coordinates are
    expressed in units of `square_size`.

    Args:
        pattern_size: Number of inner corners per row and column.
        square_size: The size of the side of a square.

    Returns:
        The 3D coordinates of the corners, shape (rows*cols, 3).
    """

    cols, rows = pattern_size
    points = np.zeros((rows * cols, 3), np.float32)
    points[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square_size
    return points


def find_chessboard(frame_gray: np.ndarray,
                    pattern_size: Tuple[int, int]) -> Optional[np.ndarray]:
    """Searches the chessboard in the given frame.

    The search is performed on a downscaled copy of the frame (much faster),
    then the corners are refined on the full resolution frame.

    Args:
        frame_gray: The frame (grayscale).
        pattern_size: Number of inner corners per row and column.

    Returns:
        The pixel coordinates of the corners (shape (n,1,2)),
        or None if the chessboard has not been found.
    """

    # search the chessboard on the downscaled frame
    small = cv.resize(frame_gray, None,
                      fx=DETECTION_SCALE, fy=DETECTION_SCALE,
                      interpolation=cv.INTER_AREA)
    flags = (cv.CALIB_CB_ADAPTIVE_THRESH
             | cv.CALIB_CB_NORMALIZE_IMAGE
             | cv.CALIB_CB_FAST_CHECK)
    found, corners = cv.findChessboardCorners(small, pattern_size, flags=flags)
    if not found:
        return None

    # scale the corners back to the full resolution
    corners = (corners / DETECTION_SCALE).astype(np.float32)

    # refine the corners with sub-pixel accuracy on the full resolution frame
    criteria = (cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT, 30, 0.001)
    corners = cv.cornerSubPix(frame_gray,
                              corners,
                              winSize=(11, 11),
                              zeroZone=(-1, -1),
                              criteria=criteria)
    return corners


def evenly_spaced(items: list, count: int) -> list:
    """Selects `count` items evenly distributed in the given list.

    Args:
        items: The list.
        count: The number of items to select.

    Returns:
        The selected items (all of them if they are less than `count`).
    """

    if len(items) <= count:
        return list(items)

    indexes = np.round(np.linspace(0, len(items) - 1, count)).astype(int)
    return [ items[i] for i in indexes ]


def calibrate_from_video(video_path: str,
                         pattern_size: Tuple[int, int] = (9, 6),
                         square_size: float = 1.0,
                         num_views: int = 30,
                         num_candidates: int = 150,
                         debug_dir: Optional[str] = None,
                         verbose: bool = True) -> CalibrationResult:
    """Calibrates the camera from a video of a chessboard.

    Args:
        video_path: The path of the calibration video.
        pattern_size: Number of inner corners per row and column
            of the chessboard.
        square_size: The size of the side of a square of the chessboard.
            It does not affect the intrinsic parameters.
        num_views: The number of views used for the calibration
            (at least `MIN_VIEWS`).
        num_candidates: The number of frames in which to search the
            chessboard (evenly distributed among the whole video).
        debug_dir: If provided, the directory where to store debug images:
            the views used for the calibration with the detected (green) and
            re-projected (red) corners, and a comparison between a
            distorted and the undistorted frame.
        verbose: Whether to print progress information.

    Returns:
        The calibration result.

    Raises:
        RuntimeError: If the chessboard is found in too few frames.
    """

    num_views = max(num_views, MIN_VIEWS)
    num_candidates = max(num_candidates, num_views)

    cap = open_video(video_path)
    width, height, _, frame_count = video_info(cap)

    # indexes of the candidate frames, evenly distributed among the video
    candidates = set(evenly_spaced(list(range(frame_count)), num_candidates))

    # search the chessboard in the candidate frames
    # (reading the video sequentially, which is faster than seeking)
    start = time.time()
    detections = []     # list of (frame index, corners)
    for frame_index in range(frame_count):
        if frame_index not in candidates:
            # skip the frame without decoding it
            if not cap.grab():
                break
            continue

        found, frame = cap.read()
        if not found:
            break

        frame_gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        corners = find_chessboard(frame_gray, pattern_size)
        if corners is not None:
            detections.append((frame_index, corners))

    if verbose:
        print(f"Chessboard found in {len(detections)}/{len(candidates)} "
              f"candidate frames ({time.time() - start:.1f} s)")

    if len(detections) < MIN_VIEWS:
        raise RuntimeError(f"chessboard found in {len(detections)} frames, "
                           f"at least {MIN_VIEWS} are required")

    object_points = chessboard_points(pattern_size, square_size)

    # first calibration, using views evenly distributed among the sequence
    start = time.time()
    views = evenly_spaced(detections, num_views)
    camera, rms, rvecs, tvecs = calibrate(views, object_points, (width, height))

    # reject the detections with a large reprojection error (e.g. corners
    # misplaced because of motion blur): the error of every detection is
    # computed with the estimated camera, and the calibration is repeated
    # using only the good detections
    errors = np.array([ view_error(corners, object_points, camera)
                        for _, corners in detections ])
    threshold = max(OUTLIER_MIN_ERROR, OUTLIER_FACTOR * np.median(errors))
    good_detections = [ detection
                        for detection, error in zip(detections, errors)
                        if error <= threshold ]
    rejected = len(detections) - len(good_detections)
    if rejected > 0 and len(good_detections) >= MIN_VIEWS:
        views = evenly_spaced(good_detections, num_views)
        camera, rms, rvecs, tvecs = \
            calibrate(views, object_points, (width, height))

    if verbose:
        print(f"Rejected {rejected} detections with reprojection error "
              f"> {threshold:.2f} px")
        print(f"Calibration with {len(views)} views "
              f"({time.time() - start:.1f} s)")

    frames = [ frame_index for frame_index, _ in views ]
    image_points = [ corners for _, corners in views ]
    view_errors = [ view_error(corners, object_points, camera, rvec, tvec)
                    for corners, rvec, tvec in zip(image_points, rvecs, tvecs) ]

    result = CalibrationResult(camera,
                               float(rms),
                               (width, height),
                               frames,
                               view_errors,
                               candidates=len(candidates),
                               detections=len(detections))

    if debug_dir:
        save_debug_images(video_path, result, pattern_size, object_points,
                          image_points, rvecs, tvecs, debug_dir)

    return result


def calibrate(views: List[Tuple[int, np.ndarray]],
              object_points: np.ndarray,
              image_size: Tuple[int, int]
              ) -> Tuple[Camera, float, List[np.ndarray], List[np.ndarray]]:
    """Calibrates the camera with `cv.calibrateCamera`.

    Uses the default flags, so the distortion is modeled with
    5 coefficients (k1, k2, p1, p2, k3).

    Args:
        views: The views, as a list of (frame index, detected corners).
        object_points: The 3D coordinates of the chessboard corners.
        image_size: The (width, height) of the images.

    Returns:
        A tuple (camera, rms, rvecs, tvecs) with the camera parameters,
        the RMS reprojection error, and the pose of the chessboard
        in each view.
    """

    rms, camera_matrix, distortion, rvecs, tvecs = \
        cv.calibrateCamera([ object_points ] * len(views),
                           [ corners for _, corners in views ],
                           image_size,
                           None,
                           None)

    return (Camera(camera_matrix, distortion.reshape(-1)),
            float(rms), list(rvecs), list(tvecs))


def view_error(corners: np.ndarray,
               object_points: np.ndarray,
               camera: Camera,
               rvec: Optional[np.ndarray] = None,
               tvec: Optional[np.ndarray] = None) -> float:
    """Computes the RMS reprojection error of a single view.

    Args:
        corners: The detected corners.
        object_points: The 3D coordinates of the chessboard corners.
        camera: The camera parameters.
        rvec: The rotation vector of the chessboard pose. If not provided,
            the pose is estimated with `solvePnP`.
        tvec: The translation vector of the chessboard pose.

    Returns:
        The RMS reprojection error (pixels).
    """

    if rvec is None or tvec is None:
        _, rvec, tvec = cv.solvePnP(object_points,
                                    corners,
                                    camera.matrix,
                                    camera.distortion)

    proj, _ = cv.projectPoints(object_points, rvec, tvec,
                               camera.matrix, camera.distortion)
    errors = np.linalg.norm(proj.reshape((-1,2)) - corners.reshape((-1,2)),
                            axis=1)
    return float(np.sqrt(np.mean(errors ** 2)))


def save_debug_images(video_path: str,
                      result: CalibrationResult,
                      pattern_size: Tuple[int, int],
                      object_points: np.ndarray,
                      image_points: List[np.ndarray],
                      rvecs: List[np.ndarray],
                      tvecs: List[np.ndarray],
                      debug_dir: str) -> None:
    """Saves the debug images of the calibration.

    For each view used in the calibration, an image with the detected
    corners (green) and the re-projected ones (red). Moreover, an image
    comparing a frame with its undistorted version.

    Args:
        video_path: The path of the calibration video.
        result: The calibration result.
        pattern_size: Number of inner corners per row and column.
        object_points: The 3D coordinates of the chessboard corners.
        image_points: The detected corners of each view.
        rvecs: The rotation vectors of each view.
        tvecs: The translation vectors of each view.
        debug_dir: The output directory.
    """

    os.makedirs(debug_dir, exist_ok=True)
    camera = result.camera
    cap = open_video(video_path)

    for i, frame_index in enumerate(result.frames):
        cap.set(cv.CAP_PROP_POS_FRAMES, frame_index)
        found, frame = cap.read()
        if not found:
            continue

        # draw the detected corners (chessboard pattern)
        cv.drawChessboardCorners(frame, pattern_size, image_points[i], True)

        # draw the re-projected corners
        proj, _ = cv.projectPoints(object_points, rvecs[i], tvecs[i],
                                   camera.matrix, camera.distortion)
        for point in proj.reshape((-1,2)):
            cv.circle(frame, point.astype(np.int32), 3, (0,0,255), -1)

        draw_text_lines(frame, [
            f"frame {frame_index}",
            f"view RMS error: {result.view_errors[i]:.3f} px",
        ])
        filename = f"view_{i:02d}_{frame_index:05d}.jpg"
        cv.imwrite(os.path.join(debug_dir, filename), frame)

    # compare a distorted frame with the undistorted one
    cap.set(cv.CAP_PROP_POS_FRAMES, result.frames[len(result.frames) // 2])
    found, frame = cap.read()
    if found:
        undistorted = Undistorter(camera, result.image_size).image(frame)
        draw_text_lines(frame, ["original"])
        draw_text_lines(undistorted, ["undistorted"])
        comparison = np.hstack((frame, undistorted))
        comparison = cv.resize(comparison, None, fx=0.5, fy=0.5,
                               interpolation=cv.INTER_AREA)
        cv.imwrite(os.path.join(debug_dir, "undistortion.jpg"), comparison)

