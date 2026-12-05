# Multi-view 3D Reconstruction & Augmented Reality

Reconstruct a colored 3D model of an object from a single video of it
spinning on a turntable, and draw virtual objects on top of it.

**[Interactive 3D viewer](https://jackroi.github.io/multi-view-3d-reconstruction/)**
· **[Write-up](https://jackroi.github.io/projects/multi-view-3d-reconstruction/)**

![Reconstruction](assets/reconstruction.jpg)

The object sits on a rotating turntable together with a circular fiducial
marker, in front of a uniform blue background, and is recorded by a
calibrated camera. Everything is implemented in Python with only
**NumPy** and **OpenCV**:

1. **Camera calibration**: intrinsic matrix and lens distortion from a
   chessboard video, fully automatic.
2. **Silhouette extraction**: foreground/background segmentation of every
   frame (seeded watershed and a custom color-based algorithm), with an
   evaluation against ground truth masks.
3. **Marker detection**: detection, identification and sub-pixel tracking
   of the 24 marks of the fiducial marker.
4. **Pose estimation**: camera pose for every frame from the marker
   (`solvePnP` IPPE or homography factorization), with mean re-projection
   error around 0.6 px.
5. **Augmented reality**: a virtual cube rendered on top of the object,
   optionally hidden where it lies behind it.
6. **Space carving**: the visual hull of the object, carved out of a voxel
   grid using every frame of the video.
7. **Voxel coloring**: surface voxels colored from the frames where they
   are visible (z-buffer visibility, normal-weighted averaging), exported
   as PLY files, with a built-in offline viewer.

| Carving | Augmented reality |
| :---: | :---: |
| ![Carving](assets/carving.jpg) | ![Augmented reality](assets/ar.jpg) |


## Setup

Python 3.9+ is required.

```bash
pip install -r requirements.txt
```

The videos and the ground truth images in `data/` are stored with
[Git LFS](https://git-lfs.com). Install it before cloning, or fetch them
afterwards:

```bash
git lfs install
git lfs pull
```

All the programs are run from the repository root as a single command
line tool, with one sub-command per step:

```bash
python -m mv3d -h
python -m mv3d <command> -h
```

The videos in `data/` are recorded with the camera on its side, so the
debug videos produced by `detect`, `ar` and `carve` are rotated by 90
degrees to show the objects upright (`--rotate 0` keeps the original
orientation). Mask videos and csv files always use the original
orientation, since they are inputs of the other commands.


## Quick start

Reconstruct an object (the camera parameters in `params/camera.json` are
already computed, see `calibrate` to recompute them):

```bash
python -m mv3d carve data/obj01.mp4 -o out -p params/segmentation/custom_obj01.json
```

This produces, in `out/`:

| File | Content |
| --- | --- |
| `obj01_voxels.ply` | point cloud with the centers of all the voxels of the object (with colors and normals) |
| `obj01_mesh.ply` | mesh of the voxels (their exposed faces), with colors |
| `obj01_carving.mp4` | debug video of the carving process |
| `obj01_model.mp4` | each frame side by side with the model rendered from the same viewpoint |

To look at the models, write a local viewer page and open it in the
browser (it works offline, without any extra dependency):

```bash
python -m mv3d view out/obj01_voxels.ply
```

The PLY files can also be opened with [MeshLab](https://www.meshlab.net/),
Blender, CloudCompare, etc. Coordinates are in millimeters, in the
reference frame of the marker (Z pointing up, the marker lies on Z = 0).

All four objects at once, each with its own segmentation parameters:

```bash
python -m mv3d carve data/obj0{1,2,3,4}.mp4 -o out -p params/segmentation/custom_obj0{1,2,3,4}.json
```

Draw the augmented reality cube:

```bash
python -m mv3d ar data/obj01.mp4 -o out --occlusion -p params/segmentation/custom_obj01.json
```


## Data

| Path | Content |
| --- | --- |
| `data/calibration.mp4` | chessboard video (9x6 inner corners) for the camera calibration |
| `data/obj01.mp4` ... `data/obj04.mp4` | the four turntable videos (1920x1080, 30 fps) |
| `data/marker.svg` | the fiducial marker placed on the turntable |
| `data/ground-truth/objXX/` | frames (`000000.png`) and their ground truth masks (`000000_mask.png`) used to evaluate the segmentation |
| `params/camera.json` | camera parameters, output of `calibrate` |
| `params/segmentation/` | segmentation parameters (watershed seeds), default and per object |


## Commands

### `calibrate`: camera calibration

```bash
python -m mv3d calibrate [video] [-o OUTPUT] [--board 9x6] [--views 30] [-d DEBUG_DIR]
```

Loads the chessboard video and estimates the intrinsic matrix K and the
distortion coefficients (k1, k2, p1, p2, k3), without any user
intervention, writing them to `params/camera.json`:

1. the chessboard is searched in 150 frames evenly distributed among the
   video (on a half resolution copy, for speed), and the corners found are
   refined with `cornerSubPix` at full resolution;
2. 30 views evenly distributed among the detections are used by
   `calibrateCamera`;
3. every detection is then scored with the estimated camera: the ones with
   a large re-projection error (corners misplaced by motion blur) are
   rejected and the calibration is repeated.

With `-d DEBUG_DIR`, the views used are saved with the detected and
re-projected corners, together with an undistorted frame.

### `segment`: silhouette extraction

```bash
python -m mv3d segment {watershed,custom,all} videos... [-o OUTPUT_DIR] [-p PARAMS] [-s]
```

Produces a binary mask video (`<video>_<algorithm>_mask.mp4`) where the
object, the cup and the turntable are white and the background is black.
Two algorithms are available:

- `watershed`: `cv.watershed` seeded with static background and foreground
  markers, read from the parameters file;
- `custom`: the background is found by thresholding a range of blue hues in
  HSV, the remaining pixels are eroded to obtain "sure foreground" seeds
  in the region of the object, and these dynamic seeds, merged with the
  static ones, drive the watershed.

`-p` overrides the default parameters of the algorithm specified in the
file, `-s` superimposes the seeds on the output video.

The parameters files have the following schema:

```jsonc
{
  "algorithm": "watershed",     // or "custom"
  "markers": {
    "background": [[100, 100], ...],    // [x, y]
    "foreground": [[1820, 100], ...]
  }
}
```

### `evaluate`: segmentation evaluation

```bash
python -m mv3d evaluate {watershed,custom,all} GROUND_TRUTH [-d [DIFF_OUTPUT_DIR]] [-p PARAMS]
```

Segments the ground truth images (a single image, a folder of images of
one object, or the folder `data/ground-truth` with all the objects) and
compares the results with the ground truth masks: confusion matrix,
accuracy, precision and recall, both on the whole image and on the region
around the object. With `-d`, "diff" images are saved: black true
negatives, white true positives, red false positives, green false
negatives.

```bash
python -m mv3d evaluate all data/ground-truth -d out/diff
```

| Algorithm | Region | Accuracy | Precision | Recall |
| --- | --- | ---: | ---: | ---: |
| watershed | whole image | 0.9885 | 0.9967 | 0.9791 |
| watershed | around the object | 0.9634 | 0.9912 | 0.8507 |
| custom | whole image | 0.9954 | 0.9967 | 0.9937 |
| custom | around the object | 0.9916 | 0.9921 | 0.9718 |

### `detect`: marker detection

```bash
python -m mv3d detect videos... [-o OUTPUT_DIR] [--flow 5] [--corner-sub-pix 3] [--fps FPS] [--rotate 90]
python -m mv3d detect videos... -c CSV...      # draw existing csv files
```

Produces a debug video (`<video>_marker.mp4`) and a csv file
(`<video>_marker.csv`) with, for every frame, the pixel coordinates of
the concave corner of each visible mark and its coordinates in the marker
reference frame:

```
FRAME,MARK_ID,Px,Py,X,Y,Z
0,0,1260.6,221.6,70.0,0.0,0.0
0,1,1294.9,195.9,67.6,-18.1,0.0
...
```

Every `--flow` frames the marks are detected from scratch: the frame is
thresholded, the contours are approximated with polygons
(`approxPolyDP`), and the polygons with 5 vertices, a reasonable area and
exactly one concave corner are kept. In the frames in between, the
vertices are tracked with Lucas-Kanade optical flow. The concave corner is
refined with `cornerSubPix`, and the id of the mark is read from the 5
dots lying between the concave corner and the opposite side. Marks with
invalid or duplicated ids are discarded.

### `ar`: augmented reality

```bash
python -m mv3d ar videos... [-o OUTPUT_DIR] [--pose {solvepnp,homography,all}]
                  [-m CSV...] [-s MASK_VIDEO...] [--occlusion] [-p PARAMS...] [-c CAMERA]
                  [--rotate 90]
```

For every frame, estimates the camera pose from the marker and draws on
the undistorted frame a virtual cube on top of the object, the axes of the
marker reference frame, the marks re-projected on the turntable and on a
virtual ring above the object, and the detected (green) and re-projected
(red) concave corners. The average re-projection error is printed at the
end. The output is `<video>_<pose-method>_ar.mp4`.

- `--pose`: `solvepnp` uses `cv.solvePnP` with the IPPE method (planar
  targets); `homography` computes the homography H between the marker plane
  and the image, and factorizes it as H = αK[r1 r2 T], recovering the
  closest rotation matrix with the SVD.
- `-m`: use precomputed marker csv files instead of detecting the marker on
  the fly.
- `--occlusion` (or `-s` with precomputed mask videos): hide the parts of
  the cube that lie behind the object, using its silhouette.

### `carve`: space carving and voxel coloring

```bash
python -m mv3d carve videos... [-o OUTPUT_DIR] [-p PARAMS...] [-n 128]
                     [--volume XMIN YMIN ZMIN XMAX YMAX ZMAX] [--pose {solvepnp,homography}]
                     [--max-error 2] [--dilation 2] [--votes 1]
                     [--no-color] [--color-step 2] [--no-video] [--rotate 90]
                     [-m CSV...] [-s MASK_VIDEO...] [-c CAMERA]
```

The volume above the cup (by default x, y in [-75, 75] mm and z in
[87, 177] mm) is divided into a grid of cubic voxels, with `-n` voxels
along its largest side. For every frame:

1. the marker is detected and the camera pose (R, T) is estimated; frames
   with too few marks or a re-projection error above `--max-error` pixels
   are skipped;
2. the silhouette is extracted (custom algorithm by default, see `-p`),
   undistorted, and slightly dilated (`--dilation`) to make the carving
   conservative;
3. the center of every remaining voxel is projected with P = K[R T]: the
   voxels that fall on the background are removed (`--votes` sets how many
   silhouettes must agree before a voxel is removed).

The remaining voxels form the visual hull of the object. The surface
voxels are then colored:

- their normals are estimated from the gradient of the smoothed occupancy
  grid;
- in every `--color-step`-th frame, the visible voxels are found with a
  z-buffer (each voxel splatted with the size of its projection), and the
  color of the pixel they project onto is accumulated, weighted by the
  cosine between the normal and the viewing direction;
- the voxels never observed (e.g. the bottom ones) take the color of
  their neighbors.

Silhouettes are computed in a thread pool, so a video takes about a
minute at the default resolution (128 x 128 x 77 voxels of 1.17 mm).
Results on a 4-core laptop, debug videos included:

| Video | Frames used | Re-projection error (mean / max) | Voxels | Time |
| --- | ---: | ---: | ---: | ---: |
| obj01 | 842 / 842 | 0.61 / 1.29 px | 87 974 | 100 s |
| obj02 | 645 / 645 | 0.59 / 1.29 px | 35 238 | 52 s |
| obj03 | 491 / 491 | 0.60 / 1.24 px | 97 602 | 57 s |
| obj04 | 607 / 607 | 0.59 / 1.21 px | 26 618 | 49 s |


### `view`: local 3D viewer

```bash
python -m mv3d view MODELS... [-o OUTPUT] [--names NAME...] [--title TITLE]
                    [--description TEXT] [--link TEXT URL]... [--no-open]
```

Writes a single self-contained HTML page (`viewer.html` next to the first
model by default) with an interactive WebGL view of the given voxel point
clouds, and opens it in the default browser. Drag to orbit, scroll to
zoom, right-drag or shift-drag to pan. The page needs no internet access
and can be shared as a single file. `--names` sets the names of the
models, and `--title`, `--description` and `--link` the header of the
page.

```bash
python -m mv3d view out/obj0{1,2,3,4}_voxels.ply
```

The same page can be published on the web. Opened with `?embed` in its URL
it shows only the 3D view, filling the frame, to be embedded in another
page with an `<iframe>` (plain scrolling scrolls the page, ctrl + scroll or
pinch zooms), and `?model=N` selects the model shown first. The
[GitHub Pages workflow](.github/workflows/pages.yml) reconstructs the four
objects from the raw videos and publishes the
[viewer](https://jackroi.github.io/multi-view-3d-reconstruction/) on every
change to the code, parameters or data.


## Project structure

```
mv3d/
├── cli.py                 command line interface
├── calibration.py         camera calibration from a chessboard video
├── camera.py              camera parameters, undistortion
├── segmentation.py        watershed and custom segmentation
├── evaluation.py          segmentation evaluation against ground truth
├── marker.py              geometry of the fiducial marker
├── detection.py           marker detection and tracking
├── pose.py                pose estimation, projection, re-projection error
├── augmented_reality.py   augmented reality rendering
├── carving.py             space carving, voxel coloring, rendering
├── ply.py                 PLY reader and writer
├── viewer.py              HTML/WebGL viewer of the models (offline or on the web)
├── drawing.py             drawing helpers for the debug videos
└── fileio.py              video and json helpers
```


## Limitations

- Space carving recovers the visual hull: concavities that never appear
  on the silhouette's border (e.g. the inside of a bowl) cannot be carved.
- The cup holding the object is part of the silhouette, so a thin cone of
  voxels just above its top always projects inside it and cannot be
  removed: it appears as a short yellow base under the objects.
- The model is only as good as the silhouettes. The gap between the legs
  of the triceratops (`obj02`) is not carved because the segmentation
  labels it as foreground. Tuning the segmentation fixes it, but it is
  left as is to show how segmentation errors carry over to the model.


## License

[MIT](LICENSE)
