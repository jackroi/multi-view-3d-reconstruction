"""PLY files reader and writer.

Reads and writes binary (little endian) PLY files, readable by MeshLab, Blender,
CloudCompare, etc. (see http://paulbourke.net/dataformats/ply/).

Provides:
    - `write_point_cloud`: a list of points (e.g. voxel centers),
      with optional colors and normals;
    - `write_mesh`: a polygonal mesh with optional vertex colors;
    - `read_vertices`: the vertices of a PLY file (e.g. a point cloud).
"""


from __future__ import annotations

import os
from typing import Optional

import numpy as np


def _open(path: str):
    """Opens the output file (binary), creating the parent directories."""

    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    return open(path, "wb")


def write_point_cloud(path: str,
                      points: np.ndarray,
                      colors: Optional[np.ndarray] = None,
                      normals: Optional[np.ndarray] = None) -> None:
    """Writes a point cloud to a PLY file.

    Args:
        path: The path of the output file.
        points: The coordinates of the points, shape (n,3).
        colors: The RGB colors (0-255) of the points, shape (n,3).
        normals: The normals of the points, shape (n,3).
    """

    n = len(points)

    # structured array with one record per vertex
    fields = [("x", "<f4"), ("y", "<f4"), ("z", "<f4")]
    if normals is not None:
        fields += [("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4")]
    if colors is not None:
        fields += [("red", "u1"), ("green", "u1"), ("blue", "u1")]

    vertices = np.empty(n, dtype=fields)
    vertices["x"], vertices["y"], vertices["z"] = np.asarray(points).T
    if normals is not None:
        vertices["nx"], vertices["ny"], vertices["nz"] = np.asarray(normals).T
    if colors is not None:
        vertices["red"], vertices["green"], vertices["blue"] = \
            np.asarray(colors).T

    header = ["ply",
              "format binary_little_endian 1.0",
              f"element vertex {n}",
              "property float x",
              "property float y",
              "property float z"]
    if normals is not None:
        header += ["property float nx",
                   "property float ny",
                   "property float nz"]
    if colors is not None:
        header += ["property uchar red",
                   "property uchar green",
                   "property uchar blue"]
    header += ["end_header"]

    with _open(path) as f:
        f.write(("\n".join(header) + "\n").encode("ascii"))
        f.write(vertices.tobytes())


def write_mesh(path: str,
               vertices: np.ndarray,
               faces: np.ndarray,
               colors: Optional[np.ndarray] = None) -> None:
    """Writes a polygonal mesh to a PLY file.

    Args:
        path: The path of the output file.
        vertices: The coordinates of the vertices, shape (n,3).
        faces: The indexes of the vertices of each face, shape (m,k)
            (e.g. k=4 for quads).
        colors: The RGB colors (0-255) of the vertices, shape (n,3).
    """

    n = len(vertices)
    m, k = faces.shape

    # vertices: structured array with one record per vertex
    fields = [("x", "<f4"), ("y", "<f4"), ("z", "<f4")]
    if colors is not None:
        fields += [("red", "u1"), ("green", "u1"), ("blue", "u1")]
    vertex_data = np.empty(n, dtype=fields)
    vertex_data["x"], vertex_data["y"], vertex_data["z"] = \
        np.asarray(vertices).T
    if colors is not None:
        vertex_data["red"], vertex_data["green"], vertex_data["blue"] = \
            np.asarray(colors).T

    # faces: each face is a list (count, index_1, ..., index_k)
    face_data = np.empty(m, dtype=[("count", "u1"), ("indexes", "<i4", (k,))])
    face_data["count"] = k
    face_data["indexes"] = faces

    header = ["ply",
              "format binary_little_endian 1.0",
              f"element vertex {n}",
              "property float x",
              "property float y",
              "property float z"]
    if colors is not None:
        header += ["property uchar red",
                   "property uchar green",
                   "property uchar blue"]
    header += [f"element face {m}",
               "property list uchar int vertex_indices",
               "end_header"]

    with _open(path) as f:
        f.write(("\n".join(header) + "\n").encode("ascii"))
        f.write(vertex_data.tobytes())
        f.write(face_data.tobytes())


# PLY property types and the corresponding numpy types
_PLY_TYPES = {
    "char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1",
    "short": "i2", "int16": "i2", "ushort": "u2", "uint16": "u2",
    "int": "i4", "int32": "i4", "uint": "u4", "uint32": "u4",
    "float": "f4", "float32": "f4", "double": "f8", "float64": "f8",
}


def read_vertices(path: str) -> np.ndarray:
    """Reads the vertices of a binary (little endian) PLY file, such as the
    point clouds written by `write_point_cloud`.

    Args:
        path: The path of the PLY file.

    Returns:
        A structured array with one record per vertex, and one field per
        vertex property (e.g. "x", "y", "z", "red", "green", "blue").

    Raises:
        ValueError: If the file is not a supported PLY file.
    """

    with open(path, "rb") as f:
        data = f.read()

    end = data.find(b"end_header\n")
    if not data.startswith(b"ply") or end < 0:
        raise ValueError(f"`{path}` is not a PLY file")
    header = data[:end].decode("ascii").splitlines()
    if "format binary_little_endian 1.0" not in header:
        raise ValueError(f"`{path}`: only binary little endian PLY files "
                         "are supported")

    # the vertex element must be the first one
    count, fields, element = 0, [], None
    for line in header:
        tokens = line.split()
        if tokens[0] == "element":
            element = tokens[1]
            if element == "vertex":
                count = int(tokens[2])
            elif not fields:
                raise ValueError(f"`{path}`: the vertices must come first")
        elif tokens[0] == "property" and element == "vertex":
            if tokens[1] == "list":
                raise ValueError(f"`{path}`: unsupported vertex property")
            fields.append((tokens[2], "<" + _PLY_TYPES[tokens[1]]))

    return np.frombuffer(data, dtype=np.dtype(fields), count=count,
                         offset=end + len(b"end_header\n"))
