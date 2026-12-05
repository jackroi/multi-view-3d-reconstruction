"""Multi-view 3D reconstruction and augmented reality from a turntable video.

A target object is placed on a rotating turntable together with a circular
fiducial marker, and is recorded by a calibrated camera. This package
provides all the steps needed to go from the raw videos to:

    - augmented reality videos, where virtual objects are drawn on top
      of the rotating object;
    - a 3D reconstruction (colored voxel model) of the object, obtained
      through silhouette-based space carving.

Modules:
    - `camera`: camera intrinsic parameters and undistortion.
    - `calibration`: camera calibration from a chessboard video.
    - `segmentation`: foreground/background segmentation (silhouettes).
    - `evaluation`: evaluation of the segmentation against ground truth.
    - `marker`: geometry of the fiducial marker.
    - `detection`: marker detection and tracking.
    - `pose`: camera pose estimation and projection.
    - `augmented_reality`: augmented reality rendering.
    - `carving`: space carving and voxel coloring.
    - `ply`: PLY file reader and writer.
    - `viewer`: local HTML/WebGL viewer of the reconstructed models.
    - `cli`: command line interface (`python -m mv3d`).
"""
