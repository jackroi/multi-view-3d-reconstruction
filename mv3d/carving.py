"""Silhouette-based space carving and voxel coloring.

Reconstructs the shape of the object from the frames of the turntable
video, taken at known (estimated from the marker) viewpoints.

The volume occupied by the object is represented by a set of voxels
distributed on a regular grid, placed on top of the cup that holds the
object. For each frame:
    1. the camera pose (R, T) is estimated from the marker;
    2. the silhouette of the object is extracted by segmentation;
    3. all the voxels are projected onto the image with the projection
       matrix P = K [R T];
    4. the voxels projected outside the silhouette (on the background)
       are removed ("carved"), as they represent empty space.
When all the frames have been processed, the remaining voxels define the
volume occupied by the object (its visual hull).

Each voxel is considered as a single 3D point (its center): a voxel is
carved if its center projects outside the silhouette.

The surface voxels are then colored, by averaging the color of the
pixels they project onto, in the frames where they are visible. The
visibility of each voxel is determined with a z-buffer, and each
observation is weighted by the cosine of the angle between the surface
normal and the viewing direction (to favour frontal views).

The outputs are:
    - a PLY point cloud with the centers of all the voxels;
    - a PLY mesh with the geometry of the voxels (their exposed faces);
    - optionally, a debug video showing the carving process, and a video
      comparing the frames with the reconstructed model rendered from
      the same viewpoint.
"""


from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

import cv2 as cv
import numpy as np

from mv3d import ply
from mv3d.camera import Camera, Undistorter
from mv3d.detection import MarkerTable, MarkerTracker
from mv3d.drawing import (VideoOutput, box_vertices, cartesian_axes_coords,
                          draw_box, draw_cartesian_axes, draw_concave_corners,
                          draw_text_lines, rotate_image, rotated_size)
from mv3d.fileio import (basename_no_ext, create_video_writer, iter_frames,
                         open_video, video_info)
from mv3d.pose import (OUTLIER_THRESHOLD, Pose, PoseEstimationMethod,
                       estimate_pose, project_points, reprojection_errors)
from mv3d.segmentation import segment_frames


# default volume to carve (marker reference frame, millimeters):
# a box placed on top of the cup that holds the object
DEFAULT_VOLUME_MIN = (-75.0, -75.0, 87.0)
DEFAULT_VOLUME_MAX = (75.0, 75.0, 177.0)

# observations of a voxel with a cosine (between the surface normal and the
# viewing direction) lower than this threshold are ignored by the coloring
MIN_VIEW_COSINE = 0.2

# color of the voxels never observed by the coloring (BGR)
DEFAULT_COLOR = (160, 160, 160)


@dataclass(frozen=True)
class VoxelGrid:
    """A regular grid of cubic voxels."""

    origin: np.ndarray
    """Coordinates of the minimum corner of the grid, shape (3,)."""

    voxel_size: float
    """Length of the side of a voxel."""

    shape: Tuple[int, int, int]
    """Number of voxels along X, Y, and Z."""


    @staticmethod
    def from_bounds(box_min: Sequence[float],
                    box_max: Sequence[float],
                    resolution: int) -> VoxelGrid:
        """Creates a grid that fills the given box.

        Args:
            box_min: The minimum corner (x, y, z) of the box.
            box_max: The maximum corner (x, y, z) of the box.
            resolution: The number of voxels along the largest side
                of the box (N for a N x N x N cube).

        Returns:
            The voxel grid.
        """

        box_min = np.asarray(box_min, dtype=np.float64)
        box_max = np.asarray(box_max, dtype=np.float64)
        extent = box_max - box_min
        if np.any(extent <= 0):
            raise ValueError("invalid volume: max must be greater than min")

        # cubic voxels, sized so that the largest side has `resolution` voxels
        voxel_size = float(extent.max() / resolution)
        shape = np.maximum(1, np.round(extent / voxel_size)).astype(int)

        # center the grid in the box
        origin = (box_min + box_max) / 2 - shape * voxel_size / 2

        return VoxelGrid(origin, voxel_size, tuple(int(s) for s in shape))


    @property
    def count(self) -> int:
        """Total number of voxels in the grid."""

        return int(np.prod(self.shape))


    @property
    def box_min(self) -> np.ndarray:
        """Minimum corner of the grid."""

        return self.origin


    @property
    def box_max(self) -> np.ndarray:
        """Maximum corner of the grid."""

        return self.origin + np.array(self.shape) * self.voxel_size


    def centers(self, flat_indexes: np.ndarray) -> np.ndarray:
        """Computes the coordinates of the centers of the given voxels.

        Args:
            flat_indexes: The (flattened) indexes of the voxels.

        Returns:
            The coordinates of the centers, shape (n,3).
        """

        ijk = np.stack(np.unravel_index(flat_indexes, self.shape), axis=-1)
        return (self.origin + (ijk + 0.5) * self.voxel_size).astype(np.float32)


@dataclass
class CarvingStep:
    """Result of carving the grid with a single silhouette."""

    kept: np.ndarray
    """Projection (pixel coordinates) of the voxels still in the set."""

    removed: np.ndarray
    """Projection (pixel coordinates) of the voxels removed."""


class SpaceCarver:
    """Carves a voxel grid using the silhouettes of the object."""

    def __init__(self,
                 grid: VoxelGrid,
                 camera_matrix: np.ndarray,
                 votes: int = 1):
        """Creates the carver: initially all the voxels are in the set.

        Args:
            grid: The voxel grid.
            camera_matrix: The intrinsic matrix K of the camera.
            votes: The number of silhouettes in which a voxel must be
                projected on the background to be removed. 1 is the
                classic space carving. Larger values make the carving
                robust to sporadic segmentation or pose errors.
        """

        self.grid = grid
        self.camera_matrix = camera_matrix
        self.votes_threshold = max(1, votes)

        # (flattened) indexes and centers of the voxels still in the set
        self.indexes = np.arange(grid.count, dtype=np.int64)
        self.centers = grid.centers(self.indexes)

        # number of times each voxel has been projected on the background
        self.votes = np.zeros(grid.count, dtype=np.uint16)


    @property
    def count(self) -> int:
        """Number of voxels still in the set."""

        return len(self.indexes)


    def carve(self, pose: Pose, silhouette: np.ndarray) -> CarvingStep:
        """Carves the grid using the silhouette seen from the given pose.

        Args:
            pose: The camera pose.
            silhouette: The (undistorted) binary silhouette: 255 for the
                object (foreground), 0 for the background.

        Returns:
            The projections of the kept and removed voxels.
        """

        height, width = silhouette.shape[:2]

        # project all the voxels onto the image: P = K [R T]
        points_2d, depth = project_points(self.centers,
                                          pose,
                                          self.camera_matrix)

        # nearest pixel of each projection
        # (only voxels in front of the camera and projected inside the image
        # can be checked, the others are kept since there is no information)
        x, y = points_2d[:,0], points_2d[:,1]
        inside = ((depth > 0)
                  & (x >= -0.5) & (x < width - 0.5)
                  & (y >= -0.5) & (y < height - 0.5))
        u = np.rint(x[inside]).astype(np.int32)
        v = np.rint(y[inside]).astype(np.int32)

        # the voxels projected on the background get a vote
        background = np.zeros(len(points_2d), dtype=bool)
        background[inside] = silhouette[v, u] == 0
        self.votes[background] += 1

        # remove the voxels with enough votes
        removed = self.votes >= self.votes_threshold
        kept = ~removed

        step = CarvingStep(points_2d[kept], points_2d[removed])

        self.indexes = self.indexes[kept]
        self.centers = self.centers[kept]
        self.votes = self.votes[kept]

        return step


    def occupancy(self) -> np.ndarray:
        """Returns the occupancy of the grid: a boolean array of shape
        `grid.shape`, True for the voxels still in the set."""

        occupancy = np.zeros(self.grid.count, dtype=bool)
        occupancy[self.indexes] = True
        return occupancy.reshape(self.grid.shape)


def box_sum(volume: np.ndarray, radius: int) -> np.ndarray:
    """Sums the values of a 3D volume in a cubic window around each voxel.

    The volume is zero-padded. The sum is computed separately along each
    axis using cumulative sums, so its cost does not depend on the radius.

    Args:
        volume: The 3D volume.
        radius: The radius of the window (size 2*radius+1).

    Returns:
        The volume of the sums.
    """

    result = volume.astype(np.float32)
    for axis in range(3):
        n = result.shape[axis]
        pad = [(0, 0)] * result.ndim
        pad[axis] = (radius + 1, radius)
        c = np.cumsum(np.pad(result, pad), axis=axis)
        upper = np.take(c, np.arange(2 * radius + 1, 2 * radius + 1 + n),
                        axis=axis)
        lower = np.take(c, np.arange(n), axis=axis)
        result = upper - lower
    return result


def surface_voxels(occupancy: np.ndarray) -> np.ndarray:
    """Finds the surface voxels: occupied voxels with at least one empty
    6-neighbor (the voxels outside the grid are considered empty).

    Args:
        occupancy: The occupancy grid.

    Returns:
        A boolean array, True for the surface voxels.
    """

    padded = np.pad(occupancy, 1, constant_values=False)
    interior = np.ones_like(occupancy)
    for axis in range(3):
        for shift in (-1, 1):
            neighbor = np.roll(padded, shift, axis=axis)[1:-1, 1:-1, 1:-1]
            interior &= neighbor
    return occupancy & ~interior


def estimate_normals(occupancy: np.ndarray, radius: int = 2) -> np.ndarray:
    """Estimates the (outward) surface normal of each voxel.

    The normal is the opposite of the gradient of the smoothed occupancy.

    Args:
        occupancy: The occupancy grid.
        radius: The radius of the box filter used to smooth the occupancy.

    Returns:
        The unit normals, shape (*occupancy.shape, 3).
    """

    smoothed = box_sum(occupancy, radius)
    gradient = np.stack(np.gradient(smoothed), axis=-1)
    norm = np.linalg.norm(gradient, axis=-1, keepdims=True)
    return -gradient / np.maximum(norm, 1e-6)


def zbuffer(points_2d: np.ndarray,
            depth: np.ndarray,
            footprint: int,
            size: Tuple[int, int]
            ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Builds a z-buffer by splatting each point as a square of pixels.

    Args:
        points_2d: The projected points (pixel coordinates), shape (n,2).
        depth: The depth of each point, shape (n,).
        footprint: The side (pixels) of the square of each point.
        size: The (width, height) of the image.

    Returns:
        A tuple (zbuf, pixels, owners), where zbuf is the flattened
        z-buffer (minimum depth of each pixel, inf if empty), and pixels,
        owners are respectively the (flattened) pixel and the index of the
        point of each splatted pixel.
    """

    width, height = size

    # offsets of the pixels of the square, centered on the point
    offsets = np.arange(footprint) - (footprint - 1) // 2
    du, dv = np.meshgrid(offsets, offsets)
    du, dv = du.reshape(-1), dv.reshape(-1)

    # pixels covered by each point
    u = np.rint(points_2d[:,0]).astype(np.int64)[:, None] + du
    v = np.rint(points_2d[:,1]).astype(np.int64)[:, None] + dv
    owners = np.broadcast_to(np.arange(len(points_2d))[:, None], u.shape)

    # keep only the pixels inside the image (and points in front of camera)
    valid = ((u >= 0) & (u < width) & (v >= 0) & (v < height)
             & (depth[:, None] > 0))
    pixels = v[valid] * width + u[valid]
    owners = owners[valid]

    # minimum depth of each pixel
    zbuf = np.full(width * height, np.inf, dtype=np.float32)
    np.minimum.at(zbuf, pixels, depth[owners])

    return zbuf, pixels, owners


def projected_size(voxel_size: float,
                   depth: np.ndarray,
                   camera_matrix: np.ndarray) -> int:
    """Approximate size (pixels) of the projection of a voxel."""

    focal = (camera_matrix[0,0] + camera_matrix[1,1]) / 2
    return max(1, int(np.ceil(voxel_size * focal / np.median(depth))))


class VoxelColorizer:
    """Colors the surface voxels, using the frames in which they are
    visible."""

    def __init__(self,
                 centers: np.ndarray,
                 normals: np.ndarray,
                 voxel_size: float,
                 camera_matrix: np.ndarray):
        """Creates the colorizer.

        Args:
            centers: The centers of the surface voxels, shape (n,3).
            normals: The normals of the surface voxels, shape (n,3).
            voxel_size: The size of the voxels.
            camera_matrix: The intrinsic matrix K of the camera.
        """

        self.centers = centers
        self.normals = normals
        self.voxel_size = voxel_size
        self.camera_matrix = camera_matrix

        # weighted sum of the observed colors, and sum of the weights
        self.color_sum = np.zeros((len(centers), 3), dtype=np.float64)
        self.weight_sum = np.zeros(len(centers), dtype=np.float64)


    def add_view(self, image: np.ndarray, pose: Pose) -> None:
        """Adds the observations of a frame.

        Args:
            image: The (undistorted) frame (BGR).
            pose: The camera pose of the frame.
        """

        height, width = image.shape[:2]

        # project the voxels
        points_2d, depth = project_points(self.centers,
                                          pose,
                                          self.camera_matrix)

        # visibility: a voxel is visible if it is the closest to the camera
        # among the voxels projected on the same pixel (z-buffer), with a
        # tolerance of a couple of voxels
        footprint = projected_size(self.voxel_size, depth, self.camera_matrix)
        zbuf, _, _ = zbuffer(points_2d, depth, footprint, (width, height))
        u = np.rint(points_2d[:,0]).astype(np.int64)
        v = np.rint(points_2d[:,1]).astype(np.int64)
        inside = (u >= 0) & (u < width) & (v >= 0) & (v < height) & (depth > 0)
        visible = np.zeros(len(points_2d), dtype=bool)
        visible[inside] = (depth[inside]
                           <= zbuf[v[inside] * width + u[inside]]
                              + 2 * self.voxel_size)

        # weight: cosine between the surface normal and the viewing direction
        view_dirs = pose.camera_center()[None, :] - self.centers
        view_dirs /= np.linalg.norm(view_dirs, axis=1, keepdims=True)
        cosines = np.sum(self.normals * view_dirs, axis=1)
        observed = visible & (cosines > MIN_VIEW_COSINE)
        if not np.any(observed):
            return

        # sample the colors (bilinear interpolation)
        map_x = points_2d[observed, 0].reshape((-1, 1)).astype(np.float32)
        map_y = points_2d[observed, 1].reshape((-1, 1)).astype(np.float32)
        colors = cv.remap(image, map_x, map_y, cv.INTER_LINEAR).reshape((-1, 3))

        weights = cosines[observed]
        self.color_sum[observed] += colors * weights[:, None]
        self.weight_sum[observed] += weights


    def colors(self) -> Tuple[np.ndarray, np.ndarray]:
        """Returns the colors of the voxels.

        Returns:
            A pair (colors, observed), where colors are the BGR colors
            (float, shape (n,3)) and observed is True for the voxels
            observed at least once.
        """

        observed = self.weight_sum > 0
        colors = np.zeros_like(self.color_sum)
        colors[observed] = (self.color_sum[observed]
                            / self.weight_sum[observed, None])
        return colors, observed


def fill_colors(occupancy: np.ndarray,
                colors: np.ndarray,
                has_color: np.ndarray,
                max_iterations: int = 100) -> np.ndarray:
    """Propagates the colors to the occupied voxels without a color
    (e.g. the hidden ones), averaging the colors of their neighbors.

    Args:
        occupancy: The occupancy grid.
        colors: The colors of the voxels, shape (*occupancy.shape, 3).
        has_color: True for the voxels with a valid color.
        max_iterations: The maximum number of propagation steps.

    Returns:
        The colors of all the voxels (the ones that cannot be reached
        get `DEFAULT_COLOR`).
    """

    colors = colors.astype(np.float32).copy()
    has_color = has_color & occupancy

    for _ in range(max_iterations):
        missing = occupancy & ~has_color
        if not np.any(missing):
            break

        # sum of the colors, and number of colored voxels, in the 3x3x3
        # neighborhood of each voxel
        count = box_sum(has_color, 1)
        sums = np.stack([ box_sum(colors[..., c] * has_color, 1)
                          for c in range(3) ], axis=-1)

        fill = missing & (count > 0)
        if not np.any(fill):
            break
        colors[fill] = sums[fill] / count[fill, None]
        has_color = has_color | fill

    colors[occupancy & ~has_color] = DEFAULT_COLOR
    return colors


def voxel_faces(occupancy: np.ndarray,
                grid: VoxelGrid,
                colors: Optional[np.ndarray] = None
                ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """Builds the mesh of the exposed faces of the voxels.

    A face of an occupied voxel is exposed if the neighbor voxel on that
    side is empty. Each face is a quad with its own 4 vertices (not shared
    with the adjacent faces), so that each voxel keeps a uniform color.

    Args:
        occupancy: The occupancy grid.
        grid: The voxel grid.
        colors: The colors of the voxels, shape (*occupancy.shape, 3).

    Returns:
        A tuple (vertices, faces, vertex_colors).
    """

    # corners of the face (offsets from the voxel minimum corner) for each
    # direction, in counter-clockwise order when seen from outside
    FACES = {
        (0, +1): [(1,0,0), (1,1,0), (1,1,1), (1,0,1)],
        (0, -1): [(0,0,0), (0,0,1), (0,1,1), (0,1,0)],
        (1, +1): [(0,1,0), (0,1,1), (1,1,1), (1,1,0)],
        (1, -1): [(0,0,0), (1,0,0), (1,0,1), (0,0,1)],
        (2, +1): [(0,0,1), (1,0,1), (1,1,1), (0,1,1)],
        (2, -1): [(0,0,0), (0,1,0), (1,1,0), (1,0,0)],
    }

    padded = np.pad(occupancy, 1, constant_values=False)

    vertices, vertex_colors = [], []
    for (axis, direction), corners in FACES.items():
        # occupied voxels whose neighbor in the given direction is empty
        neighbor = np.roll(padded, -direction, axis=axis)[1:-1, 1:-1, 1:-1]
        ijk = np.argwhere(occupancy & ~neighbor)

        # 4 vertices of each face
        corners = np.array(corners)
        face_vertices = (ijk[:, None, :] + corners[None, :, :]).reshape((-1,3))
        vertices.append(grid.origin + face_vertices * grid.voxel_size)

        if colors is not None:
            face_colors = colors[ijk[:,0], ijk[:,1], ijk[:,2]]
            vertex_colors.append(np.repeat(face_colors, 4, axis=0))

    vertices = np.concatenate(vertices).astype(np.float32)
    faces = np.arange(len(vertices), dtype=np.int32).reshape((-1, 4))
    if colors is not None:
        vertex_colors = np.concatenate(vertex_colors)
    else:
        vertex_colors = None

    return vertices, faces, vertex_colors


def render_voxels(centers: np.ndarray,
                  colors: np.ndarray,
                  normals: Optional[np.ndarray],
                  pose: Pose,
                  camera_matrix: np.ndarray,
                  voxel_size: float,
                  size: Tuple[int, int],
                  background: Optional[np.ndarray] = None) -> np.ndarray:
    """Renders the voxels from the given viewpoint (z-buffer splatting).

    Args:
        centers: The centers of the voxels, shape (n,3).
        colors: The BGR colors of the voxels, shape (n,3).
        normals: The normals of the voxels (used for a simple shading),
            or None.
        pose: The camera pose.
        camera_matrix: The intrinsic matrix K of the camera.
        voxel_size: The size of the voxels.
        size: The (width, height) of the image.
        background: The background image, or None for a black background.

    Returns:
        The rendered image.
    """

    width, height = size
    if background is None:
        image = np.zeros((height, width, 3), dtype=np.uint8)
    else:
        image = background.copy()

    if len(centers) == 0:
        return image

    points_2d, depth = project_points(centers, pose, camera_matrix)

    # shading: darken the faces not facing the camera
    shaded = colors.astype(np.float32)
    if normals is not None:
        view_dirs = pose.camera_center()[None, :] - centers
        view_dirs /= np.linalg.norm(view_dirs, axis=1, keepdims=True)
        cosines = np.clip(np.sum(normals * view_dirs, axis=1), 0, 1)
        shaded *= (0.55 + 0.45 * cosines)[:, None]
    shaded = np.clip(shaded, 0, 255).astype(np.uint8)

    # z-buffer: each pixel takes the color of the closest voxel
    footprint = projected_size(voxel_size, depth, camera_matrix) + 1
    zbuf, pixels, owners = zbuffer(points_2d, depth, footprint, size)
    closest = depth[owners] <= zbuf[pixels]
    image.reshape((-1, 3))[pixels[closest]] = shaded[owners[closest]]

    return image


@dataclass
class CarvingOptions:
    """Options of the space carving."""

    volume_min: Sequence[float] = DEFAULT_VOLUME_MIN
    """Minimum corner of the volume to carve (marker reference frame)."""

    volume_max: Sequence[float] = DEFAULT_VOLUME_MAX
    """Maximum corner of the volume to carve (marker reference frame)."""

    resolution: int = 128
    """Number of voxels along the largest side of the volume."""

    pose_method: PoseEstimationMethod = PoseEstimationMethod.SOLVEPNP
    """Camera pose estimation method."""

    max_error: float = 2.0
    """Frames with a marker re-projection RMS error larger than this
    threshold (pixels) are not used."""

    dilation: int = 2
    """Radius (pixels) of the dilation applied to the silhouettes, to
    make the carving conservative with respect to segmentation errors."""

    votes: int = 1
    """Number of silhouettes in which a voxel must be projected on the
    background to be removed."""

    color: bool = True
    """Whether to color the voxels."""

    color_step: int = 2
    """Use one frame every `color_step` frames for the coloring."""

    debug_video: bool = True
    """Whether to produce the debug videos."""

    output_fps: Optional[float] = None
    """The fps of the debug videos (None: same as input)."""

    rotation: int = 0
    """Clockwise rotation (degrees) of the debug videos."""


@dataclass
class CarvingResult:
    """Result (and statistics) of the space carving."""

    grid: VoxelGrid
    occupancy: np.ndarray
    colors: Optional[np.ndarray]
    poses: Dict[int, Pose]
    frame_count: int = 0
    skipped_no_pose: int = 0
    skipped_error: int = 0
    errors: List[float] = field(default_factory=list)
    outputs: List[str] = field(default_factory=list)


def carve_video(input_path: str,
                output_dir: str,
                camera: Camera,
                markers: Union[MarkerTable, MarkerTracker],
                silhouettes: Callable,
                options: CarvingOptions,
                verbose: bool = True) -> CarvingResult:
    """Reconstructs the object recorded in a turntable video.

    Steps:
    1. Space carving: for each frame, estimate the camera pose and
        the silhouette, and carve the voxel grid.
    2. Voxel coloring (optional): color the surface voxels using the
        frames in which they are visible.
    3. Write the outputs (PLY files and, optionally, videos).

    Args:
        input_path: The path of the video.
        output_dir: The directory where to store the outputs.
        camera: The camera parameters.
        markers: The source of the marks' coordinates: either a table
            loaded from a csv file, or a tracker that detects them
            on the fly.
        silhouettes: Callable that returns the silhouette (binary mask)
            of the given frame.
        options: The carving options.
        verbose: Whether to print progress information.

    Returns:
        The carving result.
    """

    name = basename_no_ext(input_path)
    os.makedirs(output_dir, exist_ok=True)

    def log(message: str) -> None:
        if verbose:
            print(message, flush=True)

    # step 1: space carving
    start = time.time()
    result = carve(input_path, output_dir, camera, markers, silhouettes,
                   options, verbose)
    log(f"\tCarving: {time.time() - start:.1f} s")
    log(f"\t\tframes used: {len(result.poses)}/{result.frame_count} "
        f"(not enough marks: {result.skipped_no_pose}, "
        f"re-projection error > {options.max_error} px: "
        f"{result.skipped_error})")
    if result.errors:
        log(f"\t\tmarker re-projection RMS error: "
            f"mean {np.mean(result.errors):.3f} px, "
            f"max {np.max(result.errors):.3f} px")
    log(f"\t\tvoxels: {int(result.occupancy.sum())}/{result.grid.count} "
        f"(grid {'x'.join(map(str, result.grid.shape))}, "
        f"voxel size {result.grid.voxel_size:.2f} mm)")

    if not result.occupancy.any():
        log("\tNo voxels left: nothing to save")
        return result

    occupancy = result.occupancy
    grid = result.grid
    normals = estimate_normals(occupancy)
    surface = surface_voxels(occupancy)

    # step 2: voxel coloring
    colors = None
    if options.color and result.poses:
        start = time.time()
        colors = color_voxels(input_path, camera, grid, occupancy, surface,
                              normals, result.poses, options.color_step)
        result.colors = colors
        log(f"\tColoring: {time.time() - start:.1f} s")

    # step 3: outputs
    start = time.time()

    # point cloud: centers of all the voxels
    flat = np.flatnonzero(occupancy)
    point_colors = None
    if colors is not None:
        point_colors = colors.reshape((-1, 3))[flat][:, ::-1]      # BGR->RGB
    points_path = os.path.join(output_dir, f"{name}_voxels.ply")
    ply.write_point_cloud(points_path,
                          grid.centers(flat),
                          np.clip(np.rint(point_colors), 0, 255)
                            .astype(np.uint8)
                            if point_colors is not None else None,
                          normals.reshape((-1, 3))[flat])
    result.outputs.append(points_path)

    # mesh: exposed faces of the voxels
    vertices, faces, vertex_colors = \
        voxel_faces(occupancy, grid,
                    colors[..., ::-1] if colors is not None else None)
    mesh_path = os.path.join(output_dir, f"{name}_mesh.ply")
    ply.write_mesh(mesh_path,
                   vertices,
                   faces,
                   np.clip(np.rint(vertex_colors), 0, 255).astype(np.uint8)
                     if vertex_colors is not None else None)
    result.outputs.append(mesh_path)

    log(f"\tPLY files: {time.time() - start:.1f} s")

    # video of the reconstructed model, rendered from the frames' viewpoints
    if options.debug_video and result.poses:
        start = time.time()
        model_path = os.path.join(output_dir, f"{name}_model.mp4")
        render_model_video(input_path, model_path, camera, grid, occupancy,
                           surface, normals, colors, result.poses,
                           options.output_fps, options.rotation)
        result.outputs.append(model_path)
        log(f"\tModel video: {time.time() - start:.1f} s")

    return result


def carve(input_path: str,
          output_dir: str,
          camera: Camera,
          markers: Union[MarkerTable, MarkerTracker],
          silhouettes: Callable,
          options: CarvingOptions,
          verbose: bool = True) -> CarvingResult:
    """Carves the voxel grid using all the frames of the video.

    Args:
        input_path: The path of the video.
        output_dir: The directory where to store the debug video.
        camera: The camera parameters.
        markers: The source of the marks' coordinates.
        silhouettes: Callable that returns the silhouette of a frame.
        options: The carving options.
        verbose: Whether to print progress information.

    Returns:
        The carving result (without colors).
    """

    name = basename_no_ext(input_path)

    cap = open_video(input_path)
    width, height, fps, frame_total = video_info(cap)
    undistort = Undistorter(camera, (width, height))

    grid = VoxelGrid.from_bounds(options.volume_min,
                                 options.volume_max,
                                 options.resolution)
    carver = SpaceCarver(grid, camera.matrix, options.votes)

    # kernel used to dilate the silhouettes
    kernel = None
    if options.dilation > 0:
        kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE,
                                          (2 * options.dilation + 1,
                                           2 * options.dilation + 1))

    # debug video
    out = None
    if options.debug_video:
        out_path = os.path.join(output_dir, f"{name}_carving.mp4")
        out = VideoOutput(out_path,
                          options.output_fps or fps,
                          (width, height),
                          options.rotation)

    result = CarvingResult(grid, None, None, {})

    # frames, and their silhouettes (computed in parallel, if possible)
    frames = segment_frames(iter_frames(cap), silhouettes)

    for frame_index, (frame, silhouette) in enumerate(frames):
        if verbose and frame_index % 100 == 0:
            print(f"\t\tframe {frame_index}/{frame_total}: "
                  f"{carver.count} voxels", flush=True)

        # 2D-3D correspondences of the marks
        points_2d, points_3d = markers.points(frame_index, frame)
        if silhouette is None:
            # the segmentation video ended
            break
        result.frame_count += 1

        # estimate the camera pose
        pose = estimate_pose(options.pose_method, points_3d, points_2d, camera)
        if pose is None:
            result.skipped_no_pose += 1
            if out is not None:
                out.write(undistort.image(frame),
                          lines=[f"frame {frame_index}",
                                 f"marks: {len(points_2d)} "
                                 "(not enough, frame skipped)"])
            continue

        # check the quality of the pose: re-projection error of the marks
        # (the outliers, e.g. marks with an id read wrong, have already been
        # discarded by the pose estimation)
        errors = reprojection_errors(points_3d, points_2d, pose, camera)
        inliers = errors <= OUTLIER_THRESHOLD
        rms_error = float(np.sqrt(np.mean(errors[inliers] ** 2)))
        if rms_error > options.max_error:
            result.skipped_error += 1
            if out is not None:
                out.write(undistort.image(frame),
                          lines=[f"frame {frame_index}",
                                 f"re-projection error: "
                                 f"{rms_error:.2f} px "
                                 "(too large, frame skipped)"])
            continue

        result.poses[frame_index] = pose
        result.errors.append(rms_error)

        # undistort the silhouette, so that the voxels can be projected
        # with the linear projection matrix P = K [R T]
        silhouette = undistort.image(silhouette, cv.INTER_NEAREST)
        if kernel is not None:
            silhouette = cv.dilate(silhouette, kernel)

        # carve
        step = carver.carve(pose, silhouette)

        if out is not None:
            img = undistort.image(frame)
            draw_carving_debug(img, camera, pose, grid, silhouette, step,
                               undistort.points(points_2d), points_3d)
            out.write(img, lines=[
                f"frame {frame_index}",
                f"marks: {len(points_2d)} "
                f"({np.sum(~inliers)} outliers)",
                f"re-projection error: {rms_error:.2f} px",
                f"voxels: {carver.count} (-{len(step.removed)})",
            ])

    if out is not None:
        out.release()
        result.outputs.append(out_path)

    result.occupancy = carver.occupancy()
    return result


def draw_carving_debug(img: np.ndarray,
                       camera: Camera,
                       pose: Pose,
                       grid: VoxelGrid,
                       silhouette: np.ndarray,
                       step: CarvingStep,
                       points_2d: np.ndarray,
                       points_3d: np.ndarray) -> None:
    """Draws the debug information of a carving step.

    Draws:
        - the projections of the voxels still in the set (cyan) and
          of the voxels removed in this frame (red);
        - the contour of the silhouette (yellow);
        - the box of the carved volume (white);
        - the axes of the marker reference frame;
        - the detected (green) and re-projected (red) concave corners
          of the marks.

    Args:
        img: The (undistorted) frame to draw on.
        camera: The camera parameters.
        pose: The camera pose.
        grid: The voxel grid.
        silhouette: The (undistorted) silhouette.
        step: The result of the carving step.
        points_2d: The (undistorted) detected concave corners.
        points_3d: The corresponding 3D points.
    """

    height, width = img.shape[:2]

    def project(points: np.ndarray) -> np.ndarray:
        return project_points(points, pose, camera.matrix)[0]

    # voxels: blend a color on the pixels they are projected onto
    overlay = img.copy()
    for points, color in ((step.kept, (255, 200, 0)),
                          (step.removed, (0, 0, 255))):
        u = np.rint(points[:,0]).astype(np.int64)
        v = np.rint(points[:,1]).astype(np.int64)
        inside = (u >= 0) & (u < width) & (v >= 0) & (v < height)
        overlay[v[inside], u[inside]] = color
    cv.addWeighted(overlay, 0.5, img, 0.5, 0, dst=img)

    # silhouette contour
    contours, _ = cv.findContours(silhouette,
                                  cv.RETR_EXTERNAL,
                                  cv.CHAIN_APPROX_SIMPLE)
    cv.drawContours(img, contours, -1, (0, 255, 255), 2)

    # carved volume
    draw_box(img,
             project(box_vertices(grid.box_min, grid.box_max)),
             (255, 255, 255),
             2)

    # marker reference frame
    draw_cartesian_axes(img, project(cartesian_axes_coords(35)))

    # detected and re-projected concave corners
    draw_concave_corners(img, points_2d, project(points_3d))


def color_voxels(input_path: str,
                 camera: Camera,
                 grid: VoxelGrid,
                 occupancy: np.ndarray,
                 surface: np.ndarray,
                 normals: np.ndarray,
                 poses: Dict[int, Pose],
                 color_step: int) -> np.ndarray:
    """Colors the voxels, using the frames of the video.

    Args:
        input_path: The path of the video.
        camera: The camera parameters.
        grid: The voxel grid.
        occupancy: The occupancy grid.
        surface: True for the surface voxels.
        normals: The normals of the voxels.
        poses: The camera pose of each (usable) frame.
        color_step: Use one frame every `color_step` frames.

    Returns:
        The BGR colors (float) of the voxels, shape (*grid.shape, 3).
    """

    # color the surface voxels
    surface_flat = np.flatnonzero(surface)
    colorizer = VoxelColorizer(grid.centers(surface_flat),
                               normals.reshape((-1, 3))[surface_flat],
                               grid.voxel_size,
                               camera.matrix)

    frames = set(sorted(poses)[::max(1, color_step)])

    cap = open_video(input_path)
    width, height, _, _ = video_info(cap)
    undistort = Undistorter(camera, (width, height))

    for frame_index, frame in enumerate(iter_frames(cap)):
        if frame_index > max(frames):
            break
        if frame_index in frames:
            colorizer.add_view(undistort.image(frame), poses[frame_index])

    surface_colors, observed = colorizer.colors()

    # propagate the colors to the voxels never observed
    colors = np.zeros((*grid.shape, 3), dtype=np.float32)
    has_color = np.zeros(grid.shape, dtype=bool)
    colors.reshape((-1, 3))[surface_flat] = surface_colors
    has_color.reshape(-1)[surface_flat] = observed

    return fill_colors(occupancy, colors, has_color)


def render_model_video(input_path: str,
                       output_path: str,
                       camera: Camera,
                       grid: VoxelGrid,
                       occupancy: np.ndarray,
                       surface: np.ndarray,
                       normals: np.ndarray,
                       colors: Optional[np.ndarray],
                       poses: Dict[int, Pose],
                       output_fps: Optional[float] = None,
                       rotation: int = 0) -> None:
    """Renders a video that compares each frame (left) with the
    reconstructed model rendered from the same viewpoint (right).

    Args:
        input_path: The path of the video.
        output_path: The path of the output video.
        camera: The camera parameters.
        grid: The voxel grid.
        occupancy: The occupancy grid.
        surface: True for the surface voxels.
        normals: The normals of the voxels.
        colors: The colors of the voxels, or None.
        poses: The camera pose of each (usable) frame.
        output_fps: The fps of the output video (None: same as input).
        rotation: The clockwise rotation (degrees) of the two halves.
    """

    # only the surface voxels can be visible
    surface_flat = np.flatnonzero(surface)
    centers = grid.centers(surface_flat)
    surface_normals = normals.reshape((-1, 3))[surface_flat]
    if colors is not None:
        surface_colors = colors.reshape((-1, 3))[surface_flat]
    else:
        surface_colors = np.full((len(centers), 3), DEFAULT_COLOR,
                                 dtype=np.float32)

    cap = open_video(input_path)
    width, height, fps, _ = video_info(cap)
    undistort = Undistorter(camera, (width, height))

    # render at half resolution (each half of the side by side video)
    scale = 0.5
    half_size = (int(width * scale), int(height * scale))
    half_matrix = camera.matrix.copy()
    half_matrix[:2] *= scale

    # the two halves are rotated separately, then placed side by side
    half_w, half_h = rotated_size(half_size, rotation)
    out = create_video_writer(output_path,
                              output_fps or fps,
                              (2 * half_w, half_h))

    for frame_index, frame in enumerate(iter_frames(cap)):
        if frame_index not in poses:
            continue

        frame = cv.resize(undistort.image(frame), half_size,
                          interpolation=cv.INTER_AREA)
        render = render_voxels(centers, surface_colors, surface_normals,
                               poses[frame_index], half_matrix,
                               grid.voxel_size, half_size)
        frame = rotate_image(frame, rotation)
        render = rotate_image(render, rotation)
        draw_text_lines(frame, [f"frame {frame_index}"], scale=0.7)
        draw_text_lines(render, ["reconstruction"], scale=0.7)
        out.write(np.hstack((frame, render)))

    out.release()
