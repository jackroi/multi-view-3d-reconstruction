"""Input/output helpers shared by all the programs.

Provides:
    - the default locations of the parameter files;
    - helpers to open videos, create video writers, and read json files;
    - `InputError`, raised when an input file is missing or invalid.
"""


from __future__ import annotations

import json
import os
from typing import Any, Iterator, Tuple

import cv2 as cv
import numpy as np


# root directory of the repository (parent of the `mv3d` package)
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))

# directory containing the (tunable) parameter files
PARAMS_DIR = os.path.join(REPO_ROOT, "params")

# default camera parameters (output of the `calibrate` program)
DEFAULT_CAMERA_PATH = os.path.join(PARAMS_DIR, "camera.json")

# directory containing the segmentation parameters
SEGMENTATION_PARAMS_DIR = os.path.join(PARAMS_DIR, "segmentation")


class InputError(Exception):
    """Raised when an input file is missing or invalid.

    The command line interface catches it and prints its message.
    """


def load_json(path: str) -> Any:
    """Loads a json file.

    Args:
        path: The path of the json file.

    Returns:
        The json object contained in the file.

    Raises:
        InputError: If the file does not exist or it is not valid json.
    """

    try:
        with open(path, "r") as f:
            return json.load(f)
    except OSError:
        raise InputError(f"file `{path}` not found")
    except json.JSONDecodeError:
        raise InputError(f"file `{path}` is not valid json")


def save_json(path: str, obj: Any) -> None:
    """Saves an object to a json file, creating the parent directories.

    Args:
        path: The path of the json file.
        obj: The json-serializable object to save.
    """

    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)

    with open(path, "w") as f:
        f.write(_format_json(obj) + "\n")


def _format_json(obj: Any, level: int = 0) -> str:
    """Formats a json object, indenting it, but keeping the lists of
    numbers (e.g. the rows of a matrix) on a single line."""

    pad = "  " * level

    if isinstance(obj, dict) and obj:
        items = [ f"{pad}  {json.dumps(key)}: {_format_json(value, level + 1)}"
                  for key, value in obj.items() ]
        return "{\n" + ",\n".join(items) + "\n" + pad + "}"

    if isinstance(obj, list) and any(isinstance(v, (dict, list)) for v in obj):
        items = [ f"{pad}  {_format_json(value, level + 1)}" for value in obj ]
        return "[\n" + ",\n".join(items) + "\n" + pad + "]"

    if isinstance(obj, list):
        return "[" + ", ".join(json.dumps(value) for value in obj) + "]"

    return json.dumps(obj)


def open_video(path: str) -> cv.VideoCapture:
    """Opens a video file for reading.

    Args:
        path: The path of the video.

    Returns:
        The opened `VideoCapture`.

    Raises:
        InputError: If the video cannot be opened.
    """

    cap = cv.VideoCapture(path)
    if not cap.isOpened():
        raise InputError(f"video `{path}` not found or not readable")
    return cap


def video_info(cap: cv.VideoCapture) -> Tuple[int, int, float, int]:
    """Gets the main properties of an opened video.

    Args:
        cap: The opened video.

    Returns:
        A tuple (width, height, fps, frame_count).
    """

    width = int(cap.get(cv.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv.CAP_PROP_FPS) or 30.0
    frame_count = int(cap.get(cv.CAP_PROP_FRAME_COUNT))
    return width, height, fps, frame_count


def iter_frames(cap: cv.VideoCapture) -> Iterator[np.ndarray]:
    """Iterates through all the (remaining) frames of an opened video.

    Args:
        cap: The opened video.

    Yields:
        The frames of the video (BGR images).
    """

    while cap.isOpened():
        found, frame = cap.read()
        if not found:
            break
        yield frame


def create_video_writer(path: str,
                        fps: float,
                        size: Tuple[int, int],
                        is_color: bool = True) -> cv.VideoWriter:
    """Creates a mp4 video writer, creating the parent directories.

    Args:
        path: The path of the output video.
        fps: The frame rate of the output video.
        size: The (width, height) of the output video.
        is_color: Whether the frames are color (BGR) or grayscale images.

    Returns:
        The `VideoWriter`.
    """

    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)

    fourcc = cv.VideoWriter_fourcc(*"mp4v")
    return cv.VideoWriter(path,
                          fourcc,
                          fps=fps,
                          frameSize=size,
                          isColor=is_color)


def basename_no_ext(path: str) -> str:
    """Returns the filename of `path` without directories and extension.

    For example `data/obj01.mp4` becomes `obj01`.
    """

    return os.path.splitext(os.path.basename(path))[0]
