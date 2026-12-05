"""Segmentation algorithms.

Extract the silhouette of the target object from each frame, by
performing foreground/background segmentation. The background is a
uniform blue cloth, while the foreground is composed by the object,
the cup on which it is placed, and the turntable.

Segmentation algorithms supported:
    - Watershed with tunable but static markers,
    - Custom algorithm that combines background recognition,
      morphological transformations and watershed.

Provides functions to segment both videos and images, and classes
to obtain the silhouettes frame by frame, either computing them
on the fly (`Segmenter`) or reading them from a mask video
(`MaskVideoReader`).
"""


from __future__ import annotations

import enum
import os
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Iterable, Iterator, Optional, Tuple

import cv2 as cv
import numpy as np

from mv3d.fileio import (SEGMENTATION_PARAMS_DIR, InputError,
                         create_video_writer, iter_frames, load_json,
                         open_video, video_info)


@enum.unique
class SegmentationAlgorithm(enum.Enum):
    """Segmentation algorithms supported.

    Possible values:
        - WATERSHED
        - CUSTOM
    """

    WATERSHED = enum.auto()
    """Watershed segmentation algorithm."""

    CUSTOM = enum.auto()
    """Custom segmentation algorithm."""


    @staticmethod
    def from_name(name: str) -> SegmentationAlgorithm:
        """Returns the algorithm with the given (case insensitive) name."""

        try:
            return SegmentationAlgorithm[name.upper()]
        except KeyError:
            raise InputError(f"invalid segmentation algorithm `{name}`")


def default_params_path(algorithm: SegmentationAlgorithm) -> str:
    """Returns the path of the default parameters of the given algorithm."""

    return os.path.join(SEGMENTATION_PARAMS_DIR,
                        f"{algorithm.name.lower()}_default.json")


def load_params(path: str) -> Tuple[SegmentationAlgorithm, Any]:
    """Loads the tunable parameters of a segmentation algorithm.

    The json file is expected to have the following schema:
    {
        "algorithm": "watershed",       // or "custom"
        "markers": {
            "background": [ [x, y], ... ],
            "foreground": [ [x, y], ... ]
        }
    }

    Args:
        path: The path of the json file.

    Returns:
        A pair (algorithm, params), where algorithm is the algorithm
        the parameters refer to, and params is the json object.

    Raises:
        InputError: If the file is missing or invalid.
    """

    params = load_json(path)

    if ("algorithm" not in params
            or "markers" not in params
            or "background" not in params["markers"]
            or "foreground" not in params["markers"]):
        raise InputError(f"json file `{path}` does not contain "
                         "segmentation parameters")

    return SegmentationAlgorithm.from_name(params["algorithm"]), params


class Segmenter:
    """Computes the silhouette of each frame on the fly.

    The segmentation of a frame does not depend on the other frames,
    so `segment_frames` can compute several silhouettes in parallel.
    """

    parallel = True
    """Whether the frames can be segmented in parallel (and in any order)."""

    def __init__(self, params_path: str):
        """Creates the segmenter.

        Args:
            params_path: The path of the json file containing the tunable
                parameters. The algorithm to use is the one specified
                in the file.
        """

        self.algorithm, self.params = load_params(params_path)


    def __call__(self, frame: np.ndarray) -> np.ndarray:
        """Segments the given frame.

        Args:
            frame: The frame to segment (BGR).

        Returns:
            The binary mask (255 foreground, 0 background).
        """

        return image_segmentation(self.algorithm, frame, self.params)


class MaskVideoReader:
    """Reads the silhouettes from a mask video (output of `segment`)."""

    parallel = False
    """The masks must be read sequentially, one per frame."""

    def __init__(self, path: str):
        """Opens the mask video.

        Args:
            path: The path of the mask video.
        """

        self.cap = open_video(path)


    def __call__(self, frame: Optional[np.ndarray] = None
                 ) -> Optional[np.ndarray]:
        """Reads the mask of the next frame.

        Args:
            frame: The current frame (unused). The masks are read
                in order, so this must be called once per frame.

        Returns:
            The binary mask (255 foreground, 0 background), or None
            if the mask video ended.
        """

        found, mask = self.cap.read()
        if not found:
            return None

        # convert frame to grayscale (it's a binary video), and binarize it
        # again (lossy compression introduces values different from 0, 255)
        mask = cv.cvtColor(mask, cv.COLOR_BGR2GRAY)
        _, mask = cv.threshold(mask, 127, 255, cv.THRESH_BINARY)
        return mask


def segment_frames(frames: Iterable[np.ndarray],
                   silhouettes: Callable,
                   workers: Optional[int] = None
                   ) -> Iterator[Tuple[np.ndarray, Optional[np.ndarray]]]:
    """Computes the silhouette of each frame, keeping the frames order.

    If the silhouettes source supports it (`Segmenter`), the segmentation
    of the next frames is computed in parallel by a pool of threads
    (OpenCV releases the Python GIL while processing), while the
    current frame is being used by the caller.

    Args:
        frames: The frames.
        silhouettes: Callable that returns the silhouette of a frame.
        workers: The number of threads (None: number of CPUs).

    Yields:
        The pairs (frame, silhouette).
    """

    if not getattr(silhouettes, "parallel", False):
        for frame in frames:
            yield frame, silhouettes(frame)
        return

    workers = workers or os.cpu_count() or 1
    with ThreadPoolExecutor(max_workers=workers) as executor:
        # frames submitted for the segmentation, in order
        pending = deque()
        for frame in frames:
            pending.append((frame, executor.submit(silhouettes, frame)))
            # keep at most 2 frames per thread in flight
            if len(pending) >= 2 * workers:
                frame, future = pending.popleft()
                yield frame, future.result()
        while pending:
            frame, future = pending.popleft()
            yield frame, future.result()


def segment_video(algorithm: SegmentationAlgorithm,
                  input_path: str,
                  output_path: str,
                  params: Any,
                  show_markers: bool = False) -> None:
    """Segments the input video and stores it to the output path.

    The output video is composed by grayscale binary images, where
    black represents the background, and white represents the foreground.
    In case show_markers is True, the output video will be a colored video,
    where the markers used to compute the segmentation are superimposed
    on the segmented video.

    Args:
        algorithm: The segmentation algorithm to use.
        input_path: The path of the video to segment.
        output_path: The path where to store the resulting video.
        params: Json object that contains user tunable parameters.
        show_markers: Whether to show markers over the output video.
            Default: False.
    """

    # open the video contained in input_path
    cap = open_video(input_path)
    width, height, fps, _ = video_info(cap)

    # create the output video
    # note that output video will be black and white if show_markers is False,
    # and will be colored if show_markers is True
    out = create_video_writer(output_path,
                              fps,
                              (width, height),
                              is_color=show_markers)

    # segment the frame using the given algorithm
    def segment(frame: np.ndarray) -> np.ndarray:
        return image_segmentation(algorithm, frame, params, show_markers)
    segment.parallel = True

    # process all the frames of the video (in parallel)
    for _, img in segment_frames(iter_frames(cap), segment):
        # write resulting image to output video
        out.write(img)

    out.release()


def image_segmentation(algorithm: SegmentationAlgorithm,
                       image: np.ndarray,
                       params: Any,
                       show_markers: bool = False) -> np.ndarray:
    """Segments the input image.

    The output image is a grayscale binary, where black represents
    the background, and white represents the foreground.
    In case show_markers is True, the output image will be a colored
    image (BGR), where the markers used to compute the segmentation
    are superimposed on the segmented image.

    Args:
        algorithm: The segmentation algorithm to use.
        image: The image to segment.
        params: Json object that contains user tunable parameters.
        show_markers: Whether to show markers over the output image.
            Default: False.

    Returns:
        The segmented image as a grayscale binary image, or the segmented image
        with markers superimposed as a colored image (BGR).
    """

    # segment with the given algorithm
    if algorithm == SegmentationAlgorithm.WATERSHED:
        return watershed_segmentation(image, params, show_markers)
    elif algorithm == SegmentationAlgorithm.CUSTOM:
        return custom_segmentation(image, params, show_markers)
    else:
        # should never happen
        raise ValueError(f"invalid segmentation algorithm {algorithm}")


def static_markers(shape: Tuple[int, int], params: Any) -> np.ndarray:
    """Builds the (static) watershed markers from the tunable parameters.

    Args:
        shape: The (height, width) of the image.
        params: Json object that contains user tunable parameters.

    Returns:
        The markers: 0 for unsure region, 1 for sure background,
        2 for sure foreground.
    """

    # initialize all markers to zero (unsure region)
    markers = np.zeros(shape, np.int32)

    # lists of background and foreground markers (from user provided params)
    markers_bg = params["markers"]["background"]
    markers_fg = params["markers"]["foreground"]

    # draw circles in the markers ndarray
    # 1 for sure background
    for marker in markers_bg:
        cv.circle(markers,
                  tuple(marker),    # coords
                  10,               # radius
                  1,                # color
                  -1)               # fill
    # 2 for sure foreground
    for marker in markers_fg:
        cv.circle(markers,
                  tuple(marker),    # coords
                  10,               # radius
                  2,                # color
                  -1)               # fill

    return markers


def run_watershed(image: np.ndarray,
                  markers: np.ndarray,
                  show_markers: bool) -> np.ndarray:
    """Runs watershed with the given markers, and builds the output image.

    Args:
        image: The image to segment.
        markers: The markers (1 sure background, 2 sure foreground).
        show_markers: Whether to show markers over the output image.

    Returns:
        The segmented image as a grayscale binary image, or the segmented image
        with markers superimposed as a colored image (BGR).
    """

    if show_markers:
        # make a copy to show it later
        # (since cv.watershed modifies markers inplace)
        markers_copy = markers.copy()

    # run watershed on the image using the markers
    thresholded_img = cv.watershed(image, markers)

    # make thresholded_img become a grayscale binary image
    thresholded_img[thresholded_img == -1] = 0      # borders as background
    thresholded_img[thresholded_img == 1] = 0       # background: black
    thresholded_img[thresholded_img == 2] = 255     # foreground: white
    thresholded_img = thresholded_img.astype(np.uint8)

    if show_markers:
        # superimpose markers

        # grayscale to BGR
        thresholded_img = cv.cvtColor(thresholded_img, cv.COLOR_GRAY2BGR)
        # red background markers
        thresholded_img[markers_copy == 1] = [0, 0, 255]
        # green foreground markers
        thresholded_img[markers_copy == 2] = [0, 255, 0]

    return thresholded_img


def watershed_segmentation(image: np.ndarray,
                           params: Any,
                           show_markers: bool = False) -> np.ndarray:
    """Segments the input image using watershed algorithm.

    The output image is a grayscale binary, where black represents
    the background, and white represents the foreground.
    In case show_markers is True, the output image will be a colored
    image (BGR), where the markers used to compute the segmentation
    are superimposed on the segmented image.

    The markers are obtained from the params json object, that is
    expected to have the following schema:
    {
        "algorithm": "watershed",
        "markers": {
            "background": [
                [100,100],          // [x, y]
                ...
            ],
            "foreground": [
                [1820,100],
                ...
            ]
        }
    }

    Args:
        image: The image to segment.
        params: Json object that contains user tunable parameters.
        show_markers: Whether to show markers over the output image.
            Default: False.

    Returns:
        The segmented image as a grayscale binary image, or the segmented image
        with markers superimposed as a colored image (BGR).
    """

    # static markers from the tunable parameters
    markers = static_markers(image.shape[:2], params)

    # run watershed on the image using the static markers
    return run_watershed(image, markers, show_markers)


def custom_segmentation(image: np.ndarray,
                        params: Any,
                        show_markers: bool = False) -> np.ndarray:
    """Segments the input image using a custom algorithm.

    The steps of the custom algorithms are the following:
        1. Identify probable background using a range of HSV colors.
        2. Use morphological erosion to find a set of pixels that belong
            to foreground with high probability.
        3. Merge these dynamic generated markers with some static ones
            (only dynamic markers positioned on the central region
            of the image are taken into account).
        4. Segment the image using watershed with the created markers.

    The output image is a grayscale binary, where black represents
    the background, and white represents the foreground.
    In case show_markers is True, the output image will be a colored
    image (BGR), where the markers used to compute the segmentation
    are superimposed on the segmented image.

    The starting markers are obtained from the params json object, that is
    expected to have the following schema:
    {
        "algorithm": "custom",
        "markers": {
            "background": [
                [100,100],          // [x, y]
                ...
            ],
            "foreground": [
                [1820,100],
                ...
            ]
        }
    }

    Args:
        image: The image to segment.
        params: Json object that contains user tunable parameters.
        show_markers: Whether to show markers over the output image.
            Default: False.

    Returns:
        The segmented image as a grayscale binary image, or the segmented image
        with markers superimposed as a colored image (BGR).
    """

    # static markers from the tunable parameters
    markers = static_markers(image.shape[:2], params)

    # HSV background range (blue-ish)
    lower_blue = np.array([105, 50, 50])
    upper_blue = np.array([130, 255, 255])

    # kernel for erosion
    erosion_kernel = np.ones((7,7), np.uint8)

    # BGR to HSV
    frame_hsv = cv.cvtColor(image, cv.COLOR_BGR2HSV)

    # threshold the HSV image to get only blue colors
    bg_mask = cv.inRange(frame_hsv, lower_blue, upper_blue)
    fg_mask = cv.bitwise_not(bg_mask)

    # put to 0 (that is don't give any sure indication that it is foreground)
    # all the "borders" of the image
    fg_mask[:,970:] = 0         # right part
    fg_mask[:,0:250] = 0        # left part

    # erode the foreground mask, in order to obtain a "sure" foreground mask
    sure_fg = cv.erode(fg_mask, erosion_kernel, iterations=2)

    # set sure foreground pixels to 2 (watershed markers)
    sure_fg = (sure_fg == 255).astype(np.int32) * 2
    # superimpose the dynamic sure foreground markers onto the static markers
    # the value of the foreground markers it's the largest, so np.maximum works
    refined_markers = np.maximum(markers, sure_fg)

    # run watershed on the image using the refined (dynamic) markers
    return run_watershed(image, refined_markers, show_markers)
