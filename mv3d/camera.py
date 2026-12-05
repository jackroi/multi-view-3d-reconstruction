"""Camera intrinsic parameters.

Provides the `Camera` class, holding the intrinsic matrix K and the
lens distortion coefficients (5-parameters polynomial model:
k1, k2, p1, p2, k3), and the `Undistorter` class, that efficiently
removes the lens distortion from images and points.
"""


from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import cv2 as cv
import numpy as np

from mv3d.fileio import InputError, load_json, save_json


@dataclass(frozen=True)
class Camera:
    """Intrinsic parameters of a camera."""

    matrix: np.ndarray
    """Intrinsic matrix K (3x3)."""

    distortion: np.ndarray
    """Distortion coefficients (k1, k2, p1, p2, k3)."""


    @staticmethod
    def load(path: str) -> Camera:
        """Loads the camera parameters from a json file.

        The json file is expected to contain at least the following fields:
        {
            "intrinsic_parameters": [[fx, 0, cx], [0, fy, cy], [0, 0, 1]],
            "distortion_coefficients": [k1, k2, p1, p2, k3]
        }

        Args:
            path: The path of the json file.

        Returns:
            The loaded camera parameters.

        Raises:
            InputError: If the file is missing or invalid.
        """

        params = load_json(path)

        # check presence of expected fields
        if ("intrinsic_parameters" not in params
                or "distortion_coefficients" not in params):
            raise InputError(f"json file `{path}` does not contain "
                             "camera parameters")

        matrix = np.array(params["intrinsic_parameters"], dtype=np.float64)
        distortion = np.array(params["distortion_coefficients"],
                              dtype=np.float64).reshape(-1)

        if matrix.shape != (3, 3):
            raise InputError(f"invalid intrinsic matrix in `{path}`")

        return Camera(matrix, distortion)


    def save(self, path: str, metadata: Optional[Dict[str, Any]] = None):
        """Saves the camera parameters to a json file.

        Args:
            path: The path of the json file.
            metadata: Additional (json-serializable) information to store
                in the file, e.g. the calibration error.
        """

        params = {
            "intrinsic_parameters": self.matrix.tolist(),
            "distortion_coefficients": self.distortion.reshape(-1).tolist(),
        }
        if metadata:
            params.update(metadata)

        save_json(path, params)


class Undistorter:
    """Removes the lens distortion from images and points.

    The undistortion maps used by `cv.remap` are computed just once
    (in the constructor), since they are constant for all the frames
    of a video. This is equivalent to calling `cv.undistort` on each
    frame, but much faster.

    The undistorted images keep the same intrinsic matrix K
    of the camera, so the projection of a 3D point (expressed in the
    camera reference frame) onto an undistorted image is just K @ X.
    """

    def __init__(self, camera: Camera, size: Tuple[int, int]):
        """Precomputes the undistortion maps.

        Args:
            camera: The camera parameters.
            size: The (width, height) of the images to undistort.
        """

        self.camera = camera
        self.size = size
        self.map_1, self.map_2 = \
            cv.initUndistortRectifyMap(camera.matrix,
                                       camera.distortion,
                                       R=None,
                                       newCameraMatrix=camera.matrix,
                                       size=size,
                                       m1type=cv.CV_32FC1)


    def image(self,
              image: np.ndarray,
              interpolation: int = cv.INTER_LINEAR) -> np.ndarray:
        """Undistorts an image.

        Args:
            image: The (distorted) image.
            interpolation: The interpolation method. Use
                `cv.INTER_NEAREST` for binary masks.

        Returns:
            The undistorted image.
        """

        return cv.remap(image, self.map_1, self.map_2, interpolation)


    def points(self, points: np.ndarray) -> np.ndarray:
        """Undistorts pixel coordinates.

        Args:
            points: The (distorted) pixel coordinates, shape (n, 2).

        Returns:
            The undistorted pixel coordinates, shape (n, 2).
        """

        if len(points) == 0:
            return np.zeros((0, 2), dtype=np.float64)

        return cv.undistortPoints(np.asarray(points, dtype=np.float64)
                                    .reshape((-1, 1, 2)),
                                  self.camera.matrix,
                                  self.camera.distortion,
                                  R=None,
                                  P=self.camera.matrix).reshape((-1, 2))
