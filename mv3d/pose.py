"""Camera pose estimation.

Estimates the pose (R, T) of the camera with respect to the marker
reference frame, from the 2D-3D correspondences of the marks'
concave corners, either:
    - using `cv.solvePnP` (SOLVEPNP_IPPE, suited for planar targets), or
    - computing the homography between the marker plane and the image
      plane, and factorizing it into H = alpha * K [r1 r2 T].

The pose maps points from the marker reference frame to the camera
reference frame: X_cam = R @ X_marker + T. Together with the intrinsic
matrix K, it defines the projection matrix P = K [R T] that projects
3D points (in the marker reference frame) onto the undistorted image.
"""


from __future__ import annotations

import enum
from dataclasses import dataclass
from typing import Optional, Tuple

import cv2 as cv
import numpy as np

from mv3d.camera import Camera


# minimum number of 2D-3D correspondences to estimate the pose
MIN_POINTS = 6

# correspondences with a re-projection error larger than this threshold
# (pixels) are considered outliers (e.g. a mark id read wrong)
OUTLIER_THRESHOLD = 4.0


@enum.unique
class PoseEstimationMethod(enum.Enum):
    """Camera pose estimation methods supported.

    Possible values:
        - SOLVEPNP
        - HOMOGRAPHY
    """

    SOLVEPNP = enum.auto()
    """Estimate camera pose using solvePnP (SOLVEPNP_IPPE)."""

    HOMOGRAPHY = enum.auto()
    """Estimate camera pose by computing homography and factorizing it."""


@dataclass(frozen=True)
class Pose:
    """Camera pose with respect to the marker reference frame."""

    rvec: np.ndarray
    """Rotation vector (Rodrigues representation), shape (3,1)."""

    tvec: np.ndarray
    """Translation vector, shape (3,1)."""


    @property
    def rotation(self) -> np.ndarray:
        """The rotation matrix R (3x3)."""

        return cv.Rodrigues(self.rvec)[0]


    def projection_matrix(self, camera_matrix: np.ndarray) -> np.ndarray:
        """Computes the projection matrix P = K [R T] (3x4)."""

        return camera_matrix @ np.hstack((self.rotation,
                                          self.tvec.reshape((3,1))))


    def camera_center(self) -> np.ndarray:
        """The position of the camera optical center in the marker
        reference frame: C = -R^T T."""

        return (-self.rotation.T @ self.tvec.reshape((3,1))).reshape(3)


    def to_camera(self, points_3d: np.ndarray) -> np.ndarray:
        """Transforms points from the marker to the camera reference frame.

        Args:
            points_3d: The points in the marker reference frame, shape (n,3).

        Returns:
            The points in the camera reference frame, shape (n,3).
        """

        return points_3d @ self.rotation.T + self.tvec.reshape((1,3))


def estimate_pose(method: PoseEstimationMethod,
                  points_3d: np.ndarray,
                  points_2d: np.ndarray,
                  camera: Camera,
                  reject_outliers: bool = True) -> Optional[Pose]:
    """Estimates the camera pose with the given method.

    If `reject_outliers` is True, after a first estimation the
    correspondences with a re-projection error larger than
    `OUTLIER_THRESHOLD` are discarded, and the pose is estimated again
    using only the remaining ones.

    Args:
        method: The pose estimation method.
        points_3d: The 3D points in the world (marker) reference system.
        points_2d: The corresponding 2D points in the (distorted) image.
        camera: The camera parameters.
        reject_outliers: Whether to discard the outliers.

    Returns:
        The estimated pose, or None if there are less than `MIN_POINTS`
        correspondences, or if the estimation fails.
    """

    if len(points_3d) < MIN_POINTS:
        return None

    # (contiguous arrays, as required by OpenCV)
    points_3d = np.ascontiguousarray(points_3d, np.float64).reshape((-1,3))
    points_2d = np.ascontiguousarray(points_2d, np.float64).reshape((-1,2))

    pose = _estimate_pose(method, points_3d, points_2d, camera)
    if pose is None or not reject_outliers:
        return pose

    # discard the outliers and estimate the pose again
    errors = reprojection_errors(points_3d, points_2d, pose, camera)
    inliers = errors <= OUTLIER_THRESHOLD
    if np.all(inliers):
        return pose
    if np.sum(inliers) < MIN_POINTS:
        return None
    return _estimate_pose(method, points_3d[inliers], points_2d[inliers],
                          camera)


def _estimate_pose(method: PoseEstimationMethod,
                   points_3d: np.ndarray,
                   points_2d: np.ndarray,
                   camera: Camera) -> Optional[Pose]:
    """Estimates the camera pose with the given method (no outlier
    rejection). See `estimate_pose`."""

    try:
        if method == PoseEstimationMethod.SOLVEPNP:
            rvec, tvec = estimate_pose_solvePnP(points_3d,
                                                points_2d,
                                                camera.matrix,
                                                camera.distortion)
        elif method == PoseEstimationMethod.HOMOGRAPHY:
            rvec, tvec = estimate_pose_findHomography(points_3d,
                                                      points_2d,
                                                      camera.matrix,
                                                      camera.distortion)
        else:
            # should never happen
            raise ValueError(f"invalid pose estimation method {method}")
    except (cv.error, np.linalg.LinAlgError):
        return None

    if rvec is None or tvec is None:
        return None

    return Pose(rvec.reshape((3,1)), tvec.reshape((3,1)))


def estimate_pose_solvePnP(points_3d: np.ndarray,
                           points_2d: np.ndarray,
                           camera_matrix: np.ndarray,
                           distortion_coeffs: np.ndarray
                           ) -> Tuple[np.ndarray, np.ndarray]:
    """Estimates the camera pose using `cv.solvePnP`.

    Args:
        points_3d: The 3D points in the world reference system.
        points_2d: The 2D points in the image reference system.
        camera_matrix: The matrix representing the camera intrinsic parameters.
        distortion_coeffs: The distortion coefficients.

    Returns:
        A tuple (rvec, tvec), where rvec is the rotation vector in the
        Rodrigues representation, and tvec is the translation vector.
    """

    # get rotation and translation vectors using `solvePnP`
    # (IPPE: "Infinitesimal Plane-Based Pose Estimation", for planar targets)
    found, rvec, tvec = cv.solvePnP(points_3d,
                                    points_2d,
                                    camera_matrix,
                                    distortion_coeffs,
                                    flags=cv.SOLVEPNP_IPPE)
    if not found:
        return None, None
    return rvec, tvec


def estimate_pose_findHomography(points_3d: np.ndarray,
                                 points_2d: np.ndarray,
                                 camera_matrix: np.ndarray,
                                 distortion_coeffs: np.ndarray
                                 ) -> Tuple[np.ndarray, np.ndarray]:
    """Estimates the camera pose by computing the homography and factorizing it.

    Args:
        points_3d: The 3D points in the world reference system.
        points_2d: The 2D points in the image reference system.
        camera_matrix: The matrix representing the camera intrinsic parameters.
        distortion_coeffs: The distortion coefficients.

    Returns:
        A tuple (rvec, tvec), where rvec is the rotation vector in the
        Rodrigues representation, and tvec is the translation vector.
    """

    # drop the Z-coordinate (to use `findHomography`)
    # since the points lie on the same plane
    src_points = np.delete(points_3d, 2, axis=1)

    # undistort the detected 2D coordinates of the concave corners
    dst_points = cv.undistortPoints(points_2d.reshape((-1,1,2)),
                                    camera_matrix,
                                    distortion_coeffs,
                                    R=None,
                                    P=camera_matrix)

    # compute the homography
    H, _ = cv.findHomography(src_points, dst_points, cv.RANSAC)
    if H is None:
        return None, None

    # multiply the inverse of the camera matrix K by the homography matrix
    H_1 = np.linalg.inv(camera_matrix) @ H

    # calculate the scale factor of the homography
    # (that makes the norms of the first and of the second columns
    # approximately equal to 1)
    scale = ((np.linalg.norm(H_1[:,0]) + np.linalg.norm(H_1[:,1])) / 2)

    # the homography is defined up to a scale factor (also negative):
    # choose the sign that places the marker in front of the camera (T_z > 0)
    if H_1[2,2] < 0:
        scale = -scale

    # divide the previous matrix by the scale factor
    # obtaining a matrix with the first two columns with
    # norm approximately 1
    H_2 = H_1 / scale

    # extract r1, r2, and t, and calculate r3
    r1 = H_2[:,0]               # first column of H_2
    r2 = H_2[:,1]               # second column of H_2
    r3 = np.cross(r1, r2)       # cross product
    t = H_2[:,2]                # third column of H_2

    # compose the matrix Q, that is an approximation of the rotation matrix,
    # by stacking the three columns together
    Q = np.stack((r1, r2, r3), axis=-1)

    # singular value decomposition of matrix Q
    u, _, vt = np.linalg.svd(Q)

    # compute R by dropping the matrix s of the svd
    # equivalent to set s to be the identity matrix
    # so the resulting matrix R is the well formed rotation matrix
    # (orthonormal) that minimizes the Frobenius norm of the difference
    # between R and Q
    # (eigenvalues = 1 implies orthogonality)
    R = u @ vt

    # return the rotation matrix in the Rodrigues representation,
    # and the translation vector
    return cv.Rodrigues(R)[0], t.reshape((3,1))


def project_points(points_3d: np.ndarray,
                   pose: Pose,
                   camera_matrix: np.ndarray
                   ) -> Tuple[np.ndarray, np.ndarray]:
    """Projects 3D points onto the (undistorted) image plane,
    using the projection matrix P = K [R T].

    Equivalent to `cv.projectPoints` without distortion, but also
    returns the depth of each point, and it is faster for large
    sets of points (e.g. the voxels of a grid).

    Args:
        points_3d: The array of object points expressed wrt. the world
            (marker) coordinate frame, shape (n,3).
        pose: The camera pose.
        camera_matrix: The camera intrinsic parameters matrix.

    Returns:
        A pair (points_2d, depth), where points_2d are the projected pixel
        coordinates, shape (n,2), and depth is the Z coordinate of each
        point in the camera reference frame, shape (n,).
    """

    # compute the projection matrix
    P = pose.projection_matrix(camera_matrix).astype(np.float32)

    # project the points, using homogeneous coordinates:
    # [u*w, v*w, w] = P @ [X, Y, Z, 1]
    points_3d = np.asarray(points_3d, dtype=np.float32)
    proj = points_3d @ P[:, :3].T + P[:, 3]

    # depth of each point (w, since the last row of K is [0, 0, 1])
    depth = proj[:, 2]

    # convert from homogeneous to Euclidean coordinates
    points_2d = proj[:, :2] / depth[:, None]

    return points_2d, depth


def reprojection_errors(points_3d: np.ndarray,
                        points_2d: np.ndarray,
                        pose: Pose,
                        camera: Camera) -> np.ndarray:
    """Computes the distance between the detected points and
    the projection of the corresponding 3D points.

    Args:
        points_3d: The 3D points in the world (marker) reference system.
        points_2d: The corresponding detected 2D points (distorted image).
        pose: The camera pose.
        camera: The camera parameters.

    Returns:
        The reprojection error (pixels) of each point.
    """

    proj, _ = cv.projectPoints(np.ascontiguousarray(points_3d,
                                                    dtype=np.float64),
                               pose.rvec,
                               pose.tvec,
                               camera.matrix,
                               camera.distortion)
    return np.linalg.norm(proj.reshape((-1,2)) - points_2d, axis=1)


def rmse(true_points: np.ndarray, proj_points: np.ndarray) -> float:
    """Computes the root mean squared error of the distances
    between the corresponding points in the two given arrays.

    Args:
        true_points: The true points.
        proj_points: The projected points.

    Returns:
        The root mean squared error of the distances.
    """

    # compute distances
    distances = np.linalg.norm(true_points - proj_points, axis=1)
    # compute mean squared error
    mse = np.sum(np.power(distances, 2)) / len(true_points)
    # return root mean squared error
    return float(np.sqrt(mse))


def mae(true_points: np.ndarray, proj_points: np.ndarray) -> float:
    """Computes the mean absolute error of the distances
    between the corresponding points in the two given arrays.

    Args:
        true_points: The true points.
        proj_points: The projected points.

    Returns:
        The mean absolute error of the distances.
    """

    # compute distances (always positive)
    distances = np.linalg.norm(true_points - proj_points, axis=1)
    # return the mean absolute error
    return float(np.sum(distances) / len(true_points))
