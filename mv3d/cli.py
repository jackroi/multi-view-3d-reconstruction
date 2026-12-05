"""Command line interface.

Usage:

    python -m mv3d [-h] {calibrate,segment,evaluate,detect,ar,carve,view} ...

Commands:
    calibrate   calibrate the camera from a video of a chessboard
    segment     foreground/background segmentation of videos
    evaluate    evaluate the segmentation against ground truth images
    detect      detect the marker on the turntable
    ar          draw augmented reality objects on top of the object
    carve       reconstruct the object with space carving
    view        view the reconstructed models in the browser

To obtain more detailed usage information read the documentation
or use the command line help:

    python -m mv3d -h
    python -m mv3d <command> -h
"""


from __future__ import annotations

import argparse
import enum
import glob
import os
import sys
import time
import webbrowser
from typing import Any, List, Optional, Sequence, Tuple

from mv3d import augmented_reality, calibration, carving, detection, evaluation
from mv3d import segmentation, viewer
from mv3d.camera import Camera
from mv3d.detection import MarkerTable, MarkerTracker
from mv3d.fileio import DEFAULT_CAMERA_PATH, InputError, basename_no_ext
from mv3d.pose import PoseEstimationMethod
from mv3d.segmentation import (MaskVideoReader, SegmentationAlgorithm,
                               Segmenter)


def main(argv: Optional[Sequence[str]] = None) -> None:
    """Main: runs the requested command."""

    # parse cli arguments using argparse
    args = parse_args(argv)

    # print the progress immediately, also when the output is redirected
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)

    try:
        # handle the arguments using the right command
        args.func(args)
    except InputError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        sys.exit(130)


# ---------------------------------------------------------------------------
# calibrate
# ---------------------------------------------------------------------------

def calibrate_cmd(args: argparse.Namespace) -> None:
    """Calibrates the camera as requested by the cli arguments."""

    print(f"Calibration:\t{args.video}")
    try:
        result = calibration.calibrate_from_video(
            args.video,
            pattern_size=args.board,
            square_size=args.square_size,
            num_views=args.views,
            num_candidates=args.candidates,
            debug_dir=args.debug_dir,
        )
    except RuntimeError as e:
        raise InputError(str(e))

    result.camera.save(args.output, result.metadata())

    print()
    print(f"RMS re-projection error: {result.rms_error:.4f} px")
    print("Intrinsic matrix K:")
    for row in result.camera.matrix:
        print("\t" + "  ".join(f"{v:12.4f}" for v in row))
    print("Distortion coefficients (k1, k2, p1, p2, k3):")
    print("\t" + "  ".join(f"{v:.6f}" for v in result.camera.distortion))
    print()
    print(f"Camera parameters saved to `{args.output}`")
    if args.debug_dir:
        print(f"Debug images saved to `{args.debug_dir}`")


# ---------------------------------------------------------------------------
# segment / evaluate
# ---------------------------------------------------------------------------

def segment_cmd(args: argparse.Namespace) -> None:
    """Compute the segmented video as requested by the cli arguments."""

    # get the list of algorithms to use for the segmentation
    algorithms = get_algorithms(args.algorithm)

    # load the tunable parameters as specified by the user or the defaults
    params = load_segmentation_params(args.params)

    # create the output directory (mkdir -p)
    os.makedirs(args.output_dir, exist_ok=True)

    # run the segmentation for all the videos
    for video_path in args.videos:
        # run the segmentation with all the algorithms requested
        for alg in algorithms:
            print(f"Segmentation {alg.name.lower()}:\t{video_path}")

            # output path: output_dir/(video-name)_(alg-name)_mask.mp4
            output_video_path = os.path.join(
                args.output_dir,
                f"{basename_no_ext(video_path)}_{alg.name.lower()}_mask.mp4"
            )

            # run segmentation (with the right params for the algorithm)
            segmentation.segment_video(alg,
                                       video_path,
                                       output_video_path,
                                       params[alg],
                                       args.show_markers)


def evaluate_cmd(args: argparse.Namespace) -> None:
    """Evaluate the segmentation algorithms as requested by the cli
    arguments."""

    # get the list of algorithms to use for the segmentation
    algorithms = get_algorithms(args.algorithm)

    # load the tunable parameters as specified by the user or the defaults
    params = load_segmentation_params(args.params)

    # get the ground truth filenames
    filename_match_type, ground_truth_filenames = \
        get_ground_truth_filenames(args.ground_truth)

    # exit if ground truth images not found
    if not ground_truth_filenames:
        raise InputError("ground truth images not found")

    print("Evaluation results\n")

    # run the evaluation for all the specified algorithms
    for alg in algorithms:
        # calculate 2 confusion matrixes: one for all the image pixels
        # and another for the important pixels of the image

        # empty confusion matrixes
        conf_matrix_all = evaluation.ConfusionMatrix(0, 0, 0, 0)
        conf_matrix_important = evaluation.ConfusionMatrix(0, 0, 0, 0)

        # for all the ground truth images, calculate the confusion matrixes
        # and sum them to the corresponding overall confusion matrix
        for ground_truth in ground_truth_filenames:
            # calculate confusion matrix for all the image pixels
            # and for the important pixels only
            mask_filename = get_ground_truth_mask_filename(ground_truth)
            curr_conf_matrix_all, curr_conf_matrix_important = \
                evaluation.evaluate(alg, ground_truth, mask_filename,
                                    params[alg])

            # sum confusion matrixes to the overall confusion matrixes
            conf_matrix_all += curr_conf_matrix_all
            conf_matrix_important += curr_conf_matrix_important

        # print confusion matrixes and their accuracy, precision, and recall
        for zone, conf_matrix in (("all pixels", conf_matrix_all),
                                  ("important pixels", conf_matrix_important)):
            print(f"{alg.name} ({zone})")
            print(conf_matrix)
            print(f"Accuracy   {conf_matrix.accuracy():.5f}")
            print(f"Precision  {conf_matrix.precision():.5f}")
            print(f"Recall     {conf_matrix.recall():.5f}")
            print()

    # generate diff images if requested
    if args.diff_output_dir:
        # create the output directory for the diff images (mkdir -p)
        os.makedirs(args.diff_output_dir, exist_ok=True)

        # calculate diff images for all the specified algorithms
        for alg in algorithms:
            # calculate diff images for all the specified ground truth images
            for filename in ground_truth_filenames:
                print(f"Diff image {alg.name.lower()}:\t{filename}")

                # basename without extension of the ground truth image
                output_diff_filename = basename_no_ext(filename)

                # if diff requested for multiple objects
                if filename_match_type == PathMatchType.MULTIPLE_OBJECTS:
                    # create a folder for grouping the diff images
                    # of the same object, assuming ".../objXX/ground_truth.png"
                    # as folder structure
                    obj_name = os.path.basename(
                        os.path.dirname(os.path.abspath(filename)))
                    # create output directory for this object
                    os.makedirs(os.path.join(args.diff_output_dir, obj_name),
                                exist_ok=True)
                    # include the path of the directory in the output name
                    output_diff_filename = os.path.join(obj_name,
                                                        output_diff_filename)

                # final diff image filename
                output_diff_filename = \
                    f"{output_diff_filename}_{alg.name.lower()}_diff.png"
                # full output path
                # join diff output directory path with the
                # relative path of the output file
                output_diff_path = os.path.join(args.diff_output_dir,
                                                output_diff_filename)

                # generate diff image and save it
                evaluation.diff_save(alg,
                                     filename,
                                     get_ground_truth_mask_filename(filename),
                                     output_diff_path,
                                     params[alg])


@enum.unique
class PathMatchType(enum.Enum):
    """Type of match for the input ground truth images path.

    Possible values:
        - EMPTY
        - SINGLE_IMAGE
        - SINGLE_OBJECT
        - MULTIPLE_OBJECTS
    """

    EMPTY = enum.auto()
    """No file matched."""

    SINGLE_IMAGE = enum.auto()
    """A single image matched."""

    SINGLE_OBJECT = enum.auto()
    """A single object (multiple images of the same object) matched."""

    MULTIPLE_OBJECTS = enum.auto()
    """Multiple objects matched."""


def get_ground_truth_filenames(path: str) -> Tuple[PathMatchType, List[str]]:
    """Retrieve the filenames of the ground truth images, from the path.

    If path is a directory, it is expected to contain files
    that match one of the following two patterns:
        - `??????.png`,
        - `obj??/??????.png`.

    Args:
        path: The path to search for the images.

    Returns:
        A pair (match_type, filenames), where match_type express the type
        of path match, and filenames are the paths to the found
        ground truth images.
    """

    # check existance of file or directory
    if not os.path.exists(path):
        return (PathMatchType.EMPTY, [])

    # if path is a file (not a directory)
    if os.path.isfile(path):
        # match just the file
        return (PathMatchType.SINGLE_IMAGE, [path])

    # path is a directory
    # try to see if the folder structure matches one of the expected structures
    # determined by the following glob patterns

    # glob for multiple images of a single object
    glob1 = sorted(glob.glob(os.path.join(glob.escape(path), "??????.png")))
    # glob for multiple objects
    glob2 = sorted(glob.glob(os.path.join(glob.escape(path),
                                          "obj??", "??????.png")))

    if len(glob1) > 0:
        return (PathMatchType.SINGLE_OBJECT, glob1)
    elif len(glob2) > 0:
        return (PathMatchType.MULTIPLE_OBJECTS, glob2)
    else:
        # no glob pattern matched
        return (PathMatchType.EMPTY, [])


def get_ground_truth_mask_filename(ground_truth_filename: str) -> str:
    """Returns the filename of the relative mask image.

    Args:
        ground_truth_filename: The filename (or path) of the ground truth image.

    Returns:
        The filename of the relative mask image.
    """

    # split filename (with path) from extension
    filename_without_ext, ext = os.path.splitext(ground_truth_filename)
    # the mask filename is the input filename with `_mask` inserted
    # before the extension
    return f"{filename_without_ext}_mask{ext}"


def get_algorithms(algorithm_name: str) -> List[SegmentationAlgorithm]:
    """Returns the list of algorithms associated with the given algorithm name.

    Args:
        algorithm_name: The algorithm name as expected from cli.
            Valid values: `all`, `watershed`, `custom`.

    Returns:
        The list of algorithms associated with the given algorithm name.
    """

    if algorithm_name == "all":
        return list(SegmentationAlgorithm)
    return [SegmentationAlgorithm.from_name(algorithm_name)]


def load_segmentation_params(params_path: Optional[str]
                             ) -> dict[SegmentationAlgorithm, Any]:
    """Loads the default tunable parameters and the one from params_path.

    The parameters from params_path will override the default parameters
    for the algorithm to which it is referred, based on the field `algorithm`,
    that is expected to be found inside the json file.

    Args:
        params_path: The path to the parameter file path or None.
            The file is expected to be a json file.

    Returns:
        The parameters of each algorithm.
    """

    # load default parameter files
    params = { alg: segmentation.load_params(
                        segmentation.default_params_path(alg))[1]
               for alg in SegmentationAlgorithm }

    # if custom parameters are given in input
    if params_path:
        # override the default parameters of the correct algorithm
        alg, alg_params = segmentation.load_params(params_path)
        params[alg] = alg_params

    return params


# ---------------------------------------------------------------------------
# detect
# ---------------------------------------------------------------------------

def detect_cmd(args: argparse.Namespace) -> None:
    """Runs the marker detection as requested by the cli arguments."""

    # create the output directory (mkdir -p)
    os.makedirs(args.output_dir, exist_ok=True)

    if args.csv:
        # reverse mode active (from csv to video)
        # make sure the csv files and videos are the same number
        check_same_length(args.videos, args.csv, "csv files")

    # run the recognition (or draw the csv) for all the videos
    for i, video_path in enumerate(args.videos):
        name = basename_no_ext(video_path)

        if not args.csv:
            # program run in recognition mode
            # output: (video-name)_marker.mp4 and (video-name)_marker.csv
            output_video_path = os.path.join(args.output_dir,
                                             f"{name}_marker.mp4")
            output_csv_path = os.path.join(args.output_dir,
                                           f"{name}_marker.csv")

            print(f"Detection:\t{video_path}")
            detection.detect_marker(video_path,
                                    output_video_path,
                                    output_csv_path,
                                    args.fps,
                                    args.flow,
                                    args.corner_sub_pix,
                                    args.rotate)

        else:
            # program run in "reverse" mode (draw the csv into the video)
            # output: (video-name)_marker_csv.mp4
            output_video_path = os.path.join(args.output_dir,
                                             f"{name}_marker_csv.mp4")

            print(f"Drawing:\t{video_path}")
            detection.draw_csv(video_path,
                               output_video_path,
                               args.csv[i],
                               args.fps,
                               args.rotate)


# ---------------------------------------------------------------------------
# ar
# ---------------------------------------------------------------------------

def ar_cmd(args: argparse.Namespace) -> None:
    """Renders the augmented reality video(s) as requested by cli params."""

    # get the list of methods to use for the camera pose estimation
    pose_estimation_methods = get_pose_estimation_methods(args.pose)

    camera = Camera.load(args.camera)

    check_same_length(args.videos, args.markers, "marker csv files")
    check_same_length(args.videos, args.segmentation, "segmentation videos")
    check_same_length(args.videos, args.params, "segmentation params",
                      allow_single=True)

    # create the output directory (mkdir -p)
    os.makedirs(args.output_dir, exist_ok=True)

    for i, video_path in enumerate(args.videos):
        name = basename_no_ext(video_path)

        # run the pose estimation with all the methods requested
        for method in pose_estimation_methods:
            # output path: output_dir/(video-name)_(pose-method)_ar.mp4
            output_video_path = os.path.join(
                args.output_dir, f"{name}_{method.name.lower()}_ar.mp4")

            # the sources are created for each run, since they
            # read/track the frames sequentially
            markers = marker_source(args, i)

            # silhouettes, used to hide the parts of the cube behind the object
            silhouettes = None
            if args.segmentation or args.occlusion:
                silhouettes = silhouette_source(args, i)

            print(f"Rendering ({method.name.lower()}):\t{video_path}")
            augmented_reality.render_video(method,
                                           video_path,
                                           output_video_path,
                                           camera,
                                           markers,
                                           silhouettes,
                                           args.fps,
                                           args.rotate)


def get_pose_estimation_methods(pose_method_name_cli: str
                               ) -> List[PoseEstimationMethod]:
    """Returns the list of pose estimation methods associated
    with the given `pose_method_name_cli`.

    Args:
        pose_method_name_cli: The pose estimation method name
            as expected from cli.
            Valid values: `all`, `solvepnp`, `homography`.

    Returns:
        The list of methods associated with the given name.
    """

    if pose_method_name_cli == "all":
        return list(PoseEstimationMethod)
    return [PoseEstimationMethod[pose_method_name_cli.upper()]]


# ---------------------------------------------------------------------------
# carve
# ---------------------------------------------------------------------------

def carve_cmd(args: argparse.Namespace) -> None:
    """Reconstructs the object(s) as requested by the cli arguments."""

    camera = Camera.load(args.camera)

    check_same_length(args.videos, args.markers, "marker csv files")
    check_same_length(args.videos, args.segmentation, "segmentation videos")
    check_same_length(args.videos, args.params, "segmentation params",
                      allow_single=True)

    if any(vmax <= vmin for vmin, vmax in zip(args.volume[:3],
                                              args.volume[3:])):
        raise InputError("invalid volume: each max must be greater than "
                         "the corresponding min")
    if args.resolution < 1:
        raise InputError("the resolution must be at least 1")

    options = carving.CarvingOptions(
        volume_min=args.volume[:3],
        volume_max=args.volume[3:],
        resolution=args.resolution,
        pose_method=PoseEstimationMethod[args.pose.upper()],
        max_error=args.max_error,
        dilation=args.dilation,
        votes=args.votes,
        color=not args.no_color,
        color_step=args.color_step,
        debug_video=not args.no_video,
        output_fps=args.fps,
        rotation=args.rotate,
    )

    for i, video_path in enumerate(args.videos):
        print(f"Space carving:\t{video_path}")
        start = time.time()

        result = carving.carve_video(video_path,
                                     args.output_dir,
                                     camera,
                                     marker_source(args, i),
                                     silhouette_source(args, i),
                                     options)

        print(f"\tTotal: {time.time() - start:.1f} s")
        for output in result.outputs:
            print(f"\tOutput: {output}")
        print()


# ---------------------------------------------------------------------------
# view
# ---------------------------------------------------------------------------

def view_cmd(args: argparse.Namespace) -> None:
    """Writes the HTML viewer of the given models, and opens it."""

    output = args.output or os.path.join(
        os.path.dirname(args.models[0]) or ".", "viewer.html")

    viewer.write_viewer(args.models, output, names=args.names,
                        title=args.title, description=args.description,
                        links=args.link or ())
    print(f"Viewer saved to `{output}`")

    if not args.no_open:
        url = "file://" + os.path.abspath(output)
        if not webbrowser.open(url):
            print(f"Open {url} in a browser")


# ---------------------------------------------------------------------------
# helpers shared by ar and carve
# ---------------------------------------------------------------------------

def check_same_length(videos: List[str],
                      items: Optional[List[str]],
                      what: str,
                      allow_single: bool = False) -> None:
    """Makes sure that a list of per-video inputs matches the videos.

    Args:
        videos: The list of videos.
        items: The list of per-video inputs (or None if not provided).
        what: The name of the inputs, for the error message.
        allow_single: Whether a single input (shared by all the videos)
            is allowed.

    Raises:
        InputError: If the lengths don't match.
    """

    if items is None:
        return
    if allow_single and len(items) == 1:
        return
    if len(items) != len(videos):
        raise InputError(f"number of videos and {what} doesn't match")


def marker_source(args: argparse.Namespace, i: int):
    """Returns the source of the marks' coordinates for the i-th video:
    the given csv file, or a tracker that detects them on the fly."""

    if args.markers:
        return MarkerTable(args.markers[i])
    return MarkerTracker(args.flow, args.corner_sub_pix)


def silhouette_source(args: argparse.Namespace, i: int):
    """Returns the source of the silhouettes for the i-th video:
    the given mask video, or a segmenter that computes them on the fly."""

    if args.segmentation:
        return MaskVideoReader(args.segmentation[i])
    params = args.params[i if len(args.params) > 1 else 0]
    return Segmenter(params)


# ---------------------------------------------------------------------------
# argument parsing
# ---------------------------------------------------------------------------

def board_size(value: str) -> Tuple[int, int]:
    """Parses a chessboard size in the format COLSxROWS (e.g. 9x6)."""

    try:
        cols, rows = (int(v) for v in value.lower().split("x"))
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"invalid board size `{value}`, expected e.g. 9x6")
    return cols, rows


def add_tracking_args(parser: argparse.ArgumentParser) -> None:
    """Adds the parameters of the marker detection."""

    parser.add_argument(
        "--flow",
        type=int,
        default=5,
        help="how many frames before recalculating the marker points "
             "from scratch (tracking them with optical flow in between), "
             "default 5"
    )

    parser.add_argument(
        "--corner-sub-pix",
        type=int,
        default=3,
        help="window size of the corner refinement function "
             "(0 means disabled), default 3"
    )


def add_rotate_arg(parser: argparse.ArgumentParser) -> None:
    """Adds the rotation of the output videos."""

    parser.add_argument(
        "--rotate",
        type=int,
        choices=[0, 90, 180, 270],
        default=90,
        help="rotate the output videos clockwise by this angle (degrees); "
             "the default 90 shows upright the objects of the videos in "
             "data/, which are recorded sideways"
    )


def add_sources_args(parser: argparse.ArgumentParser) -> None:
    """Adds the arguments to provide precomputed marker coordinates and
    silhouettes, or the parameters to compute them on the fly."""

    parser.add_argument(
        "-m",
        "--markers",
        nargs="+",
        help="list of marker csv files (output of `detect`), one per video; "
             "if not provided the marker is detected on the fly"
    )

    parser.add_argument(
        "-s",
        "--segmentation",
        nargs="+",
        help="list of mask videos (output of `segment`), one per video; "
             "if not provided the silhouettes are computed on the fly"
    )

    parser.add_argument(
        "-p",
        "--params",
        nargs="+",
        default=[ segmentation.default_params_path(
                      SegmentationAlgorithm.CUSTOM) ],
        help="segmentation parameters file(s), used to compute the "
             "silhouettes on the fly: one shared by all the videos, "
             "or one per video; the algorithm is the one specified in the "
             "file, default params/segmentation/custom_default.json"
    )

    parser.add_argument(
        "-c",
        "--camera",
        default=DEFAULT_CAMERA_PATH,
        help="camera parameters (output of `calibrate`), "
             "default params/camera.json"
    )

    add_tracking_args(parser)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Define the argparse parser for the cli arguments.

    Returns:
        A dictionary-like with that maps argument name to argument value.
    """

    # create the top-level parser
    parser = argparse.ArgumentParser(
        prog="python -m mv3d",
        description="Multi-view 3D reconstruction and augmented reality "
                    "from turntable videos"
    )
    subparsers = parser.add_subparsers(
        dest="command",
        required=True,
        metavar="command"
    )

    # ---- calibrate -------------------------------------------------------
    parser_calibrate = subparsers.add_parser(
        "calibrate",
        help="calibrate the camera from a video of a chessboard",
        description="Estimate the intrinsic parameters of the camera "
                    "(intrinsic matrix K and 5 distortion coefficients) "
                    "from a video of a chessboard, without any user "
                    "intervention."
    )
    parser_calibrate.add_argument(
        "video",
        nargs="?",
        default="data/calibration.mp4",
        help="calibration video, default data/calibration.mp4"
    )
    parser_calibrate.add_argument(
        "-o",
        "--output",
        default=DEFAULT_CAMERA_PATH,
        help="output json file, default params/camera.json"
    )
    parser_calibrate.add_argument(
        "--board",
        type=board_size,
        default=(9, 6),
        help="number of inner corners of the chessboard (COLSxROWS), "
             "default 9x6"
    )
    parser_calibrate.add_argument(
        "--square-size",
        type=float,
        default=1.0,
        help="size of a square of the chessboard (it does not affect the "
             "intrinsic parameters), default 1"
    )
    parser_calibrate.add_argument(
        "--views",
        type=int,
        default=30,
        help=f"number of views used for the calibration "
             f"(at least {calibration.MIN_VIEWS}), default 30"
    )
    parser_calibrate.add_argument(
        "--candidates",
        type=int,
        default=150,
        help="number of frames (evenly distributed) in which to search "
             "the chessboard, default 150"
    )
    parser_calibrate.add_argument(
        "-d",
        "--debug-dir",
        help="directory where to store debug images (detected and "
             "re-projected corners, undistorted frame)"
    )
    parser_calibrate.set_defaults(func=calibrate_cmd)

    # ---- segment ---------------------------------------------------------
    parser_segment = subparsers.add_parser(
        "segment",
        help="foreground/background segmentation of videos",
        description="Segment each frame of the videos to extract the "
                    "silhouette of the target object."
    )
    parser_segment.add_argument(
        "algorithm",
        choices=["watershed", "custom", "all"],
        help="segmentation algorithm"
    )
    parser_segment.add_argument(
        "videos",
        nargs="+",
        help="list of videos to segment"
    )
    parser_segment.add_argument(
        "-o",
        "--output-dir",
        default=".",
        help="output directory, default current working directory"
    )
    parser_segment.add_argument(
        "-p",
        "--params",
        help="path to file containing tunable parameters for the algorithm"
    )
    parser_segment.add_argument(
        "-s",
        "--show-markers",
        default=False,
        action="store_true",
        help="superimpose markers used in the segmentation process "
             "to the output video"
    )
    parser_segment.set_defaults(func=segment_cmd)

    # ---- evaluate --------------------------------------------------------
    parser_evaluate = subparsers.add_parser(
        "evaluate",
        help="evaluate the segmentation against ground truth images",
        description="Evaluate the segmentation quality (confusion matrix, "
                    "accuracy, precision, recall) based on ground truth "
                    "images."
    )
    parser_evaluate.add_argument(
        "algorithm",
        choices=["watershed", "custom", "all"],
        help="segmentation algorithm"
    )
    parser_evaluate.add_argument(
        "ground_truth",
        help="single image or folder"
    )
    parser_evaluate.add_argument(
        "-d",
        "--diff",
        nargs="?",
        const=".",
        default=False,
        dest="diff_output_dir",
        help="compute diff image and optionally specify an output directory, "
             "default current working directory"
    )
    parser_evaluate.add_argument(
        "-p",
        "--params",
        help="path to file containing tunable parameters for the algorithm"
    )
    parser_evaluate.set_defaults(func=evaluate_cmd)

    # ---- detect ----------------------------------------------------------
    parser_detect = subparsers.add_parser(
        "detect",
        help="detect the marker on the turntable",
        description="Detect the marker in the video of a rotating "
                    "turntable: produce a debug video and a csv file with "
                    "the coordinates of the concave corner of each mark, "
                    "both in the image and in the marker reference frame."
    )
    parser_detect.add_argument(
        "videos",
        nargs="+",
        help="list of videos"
    )
    parser_detect.add_argument(
        "-o",
        "--output-dir",
        default=".",
        help="output directory, default current working directory"
    )
    parser_detect.add_argument(
        "--fps",
        type=float,
        help="fps of the output video, default same as input"
    )
    parser_detect.add_argument(
        "-c",
        "--csv",
        nargs="+",
        help="run program in reverse mode: draw the given csv file(s) into "
             "the given video(s)"
    )
    add_tracking_args(parser_detect)
    add_rotate_arg(parser_detect)
    parser_detect.set_defaults(func=detect_cmd)

    # ---- ar --------------------------------------------------------------
    parser_ar = subparsers.add_parser(
        "ar",
        help="draw augmented reality objects on top of the object",
        description="Compute the pose of the marker with respect to the "
                    "camera and draw a virtual cube on top of the rotating "
                    "object."
    )
    parser_ar.add_argument(
        "videos",
        nargs="+",
        help="list of videos"
    )
    parser_ar.add_argument(
        "--pose",
        choices=["solvepnp", "homography", "all"],
        default="solvepnp",
        help="pose estimation method, default solvepnp"
    )
    parser_ar.add_argument(
        "--occlusion",
        action="store_true",
        help="hide the parts of the cube behind the object, computing the "
             "silhouettes on the fly (implied by --segmentation)"
    )
    parser_ar.add_argument(
        "-o",
        "--output-dir",
        default=".",
        help="output directory, default current working directory"
    )
    parser_ar.add_argument(
        "--fps",
        type=float,
        help="fps of the output video, default same as input"
    )
    add_sources_args(parser_ar)
    add_rotate_arg(parser_ar)
    parser_ar.set_defaults(func=ar_cmd)

    # ---- carve -----------------------------------------------------------
    parser_carve = subparsers.add_parser(
        "carve",
        help="reconstruct the object with space carving",
        description="Reconstruct the shape of the object with "
                    "silhouette-based space carving, color the voxels, and "
                    "save them as PLY files (point cloud of the voxel "
                    "centers, and mesh of the voxel faces)."
    )
    parser_carve.add_argument(
        "videos",
        nargs="+",
        help="list of videos"
    )
    parser_carve.add_argument(
        "-o",
        "--output-dir",
        default=".",
        help="output directory, default current working directory"
    )
    parser_carve.add_argument(
        "-n",
        "--resolution",
        type=int,
        default=128,
        help="number of voxels along the largest side of the volume "
             "(N for a N x N x N grid), default 128"
    )
    parser_carve.add_argument(
        "--volume",
        type=float,
        nargs=6,
        metavar=("XMIN", "YMIN", "ZMIN", "XMAX", "YMAX", "ZMAX"),
        default=[*carving.DEFAULT_VOLUME_MIN, *carving.DEFAULT_VOLUME_MAX],
        help="volume to carve, in the marker reference frame (mm), "
             "default %(default)s"
    )
    parser_carve.add_argument(
        "--pose",
        choices=["solvepnp", "homography"],
        default="solvepnp",
        help="pose estimation method, default solvepnp"
    )
    parser_carve.add_argument(
        "--max-error",
        type=float,
        default=2.0,
        help="skip the frames with a marker re-projection RMS error larger "
             "than this threshold (pixels), default 2"
    )
    parser_carve.add_argument(
        "--dilation",
        type=int,
        default=2,
        help="radius (pixels) of the dilation applied to the silhouettes, "
             "default 2"
    )
    parser_carve.add_argument(
        "--votes",
        type=int,
        default=1,
        help="number of silhouettes in which a voxel must be projected on "
             "the background to be carved, default 1"
    )
    parser_carve.add_argument(
        "--no-color",
        action="store_true",
        help="do not color the voxels"
    )
    parser_carve.add_argument(
        "--color-step",
        type=int,
        default=2,
        help="use one frame every COLOR_STEP for the coloring, default 2"
    )
    parser_carve.add_argument(
        "--no-video",
        action="store_true",
        help="do not produce the debug videos (faster)"
    )
    parser_carve.add_argument(
        "--fps",
        type=float,
        help="fps of the debug videos, default same as input"
    )
    add_sources_args(parser_carve)
    add_rotate_arg(parser_carve)
    parser_carve.set_defaults(func=carve_cmd)

    # ---- view ------------------------------------------------------------
    parser_view = subparsers.add_parser(
        "view",
        help="view the reconstructed models in the browser",
        description="Write a self-contained HTML page (no internet needed) "
                    "with an interactive 3D view of the given voxel models, "
                    "and open it in the default browser."
    )
    parser_view.add_argument(
        "models",
        nargs="+",
        help="voxel point clouds written by `carve` (<video>_voxels.ply)"
    )
    parser_view.add_argument(
        "-o",
        "--output",
        help="output HTML file, default viewer.html next to the first model"
    )
    parser_view.add_argument(
        "--names",
        nargs="+",
        help="names of the models shown in the viewer (one per model), "
             "default the file names"
    )
    parser_view.add_argument(
        "--title",
        default="Voxel Models",
        help="title of the page, default %(default)s"
    )
    parser_view.add_argument(
        "--description",
        default="",
        help="short text shown below the title"
    )
    parser_view.add_argument(
        "--link",
        nargs=2,
        action="append",
        metavar=("TEXT", "URL"),
        help="link shown below the title (repeatable)"
    )
    parser_view.add_argument(
        "--no-open",
        action="store_true",
        help="do not open the page in the browser"
    )
    parser_view.set_defaults(func=view_cmd)

    # parse arguments
    return parser.parse_args(argv)
