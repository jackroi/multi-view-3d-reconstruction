"""Local 3D viewer for the reconstructed voxel models.

Converts one or more voxel point clouds (the `<video>_voxels.ply` files
written by `carve`) into a single self-contained HTML page, that renders
the models with WebGL in any browser, without internet access or
external libraries. The same page can be published on the web (e.g. GitHub
Pages) and embedded in other pages with an iframe: with `?embed` in its URL
it fills the frame with the 3D view only.

Only the exposed faces of the voxels are stored in the page, each with
the color of its voxel, slightly darkened depending on the direction
it faces (a fixed shading that gives the voxels their 3D look).
"""


from __future__ import annotations

import base64
import json
import os
import html
from typing import List, Optional, Sequence, Tuple

import numpy as np

from mv3d import ply
from mv3d.fileio import InputError, basename_no_ext


# color of the voxels of point clouds without colors (RGB)
DEFAULT_RGB = (160, 160, 160)


def load_model(path: str, name: Optional[str] = None) -> dict:
    """Loads a voxel point cloud and prepares it for the viewer.

    The voxel grid is recovered from the voxel centers (they lie on a
    regular lattice), then the exposed faces of each surface voxel are
    found: a face is exposed if the neighbor voxel on that side is empty.

    Args:
        path: The path of the PLY point cloud (voxel centers).
        name: The name of the model shown in the viewer, default the file
            name without the `_voxels.ply` suffix.

    Returns:
        The model, as a json-serializable dict. Its `data` field contains,
        base64 encoded, one 10 bytes record per surface voxel: grid indexes
        i, j, k (uint16), color r, g, b (uint8), and the mask of the exposed
        faces (uint8, bits: +x, -x, +y, -y, +z, -z).

    Raises:
        InputError: If the file cannot be read or does not contain voxels.
    """

    try:
        with open(path, "rb") as f:
            header = f.read(4096)
        if b"element face" in header.split(b"end_header")[0]:
            raise InputError(f"`{path}` is a mesh: pass the voxel point "
                             "cloud (`<video>_voxels.ply`)")
        vertices = ply.read_vertices(path)
    except OSError:
        raise InputError(f"file `{path}` not found")
    except ValueError as e:
        raise InputError(str(e))

    if len(vertices) == 0:
        raise InputError(f"`{path}` does not contain voxels")

    xyz = np.stack([vertices[c] for c in "xyz"], axis=1).astype(np.float64)
    names = vertices.dtype.names
    if all(c in names for c in ("red", "green", "blue")):
        rgb = np.stack([vertices[c] for c in ("red", "green", "blue")],
                       axis=1).astype(np.uint8)
    else:
        rgb = np.tile(np.array(DEFAULT_RGB, dtype=np.uint8), (len(xyz), 1))

    # voxel size: smallest distance between two lattice coordinates
    steps = [ np.diff(np.unique(np.round(xyz[:, axis], 4)))
              for axis in range(3) ]
    steps = np.concatenate([ s[s > 1e-3] for s in steps ])
    voxel_size = float(steps.min()) if len(steps) else 1.0

    # grid indexes of the voxels
    box_min = xyz.min(axis=0)
    ijk = np.rint((xyz - box_min) / voxel_size).astype(np.int64)
    shape = tuple(int(s) for s in ijk.max(axis=0) + 1)
    if max(shape) > 65535:
        raise InputError(f"`{path}`: the voxel grid is too large")

    occupancy = np.zeros(shape, dtype=bool)
    occupancy[tuple(ijk.T)] = True

    # mask of the exposed faces of each voxel
    padded = np.pad(occupancy, 1, constant_values=False)
    masks = np.zeros(shape, dtype=np.uint8)
    bit = 0
    for axis in range(3):
        for direction in (1, -1):
            neighbor = np.roll(padded, -direction, axis=axis)[1:-1, 1:-1, 1:-1]
            masks |= (occupancy & ~neighbor).astype(np.uint8) << bit
            bit += 1
    mask = masks[tuple(ijk.T)]
    surface = mask > 0

    records = np.zeros(int(surface.sum()),
                       dtype=[("ijk", "<u2", (3,)), ("rgb", "u1", (3,)),
                              ("mask", "u1")])
    records["ijk"] = ijk[surface]
    records["rgb"] = rgb[surface]
    records["mask"] = mask[surface]

    size = xyz.max(axis=0) - box_min + voxel_size

    return {
        "name": name or basename_no_ext(path).replace("_voxels", ""),
        "origin": (box_min - voxel_size / 2).round(4).tolist(),
        "voxelSize": round(voxel_size, 6),
        "voxels": int(len(xyz)),
        "surface": int(surface.sum()),
        "size": size.round(1).tolist(),
        "data": base64.b64encode(records.tobytes()).decode("ascii"),
    }


def write_viewer(ply_paths: List[str],
                 output_path: str,
                 names: Optional[Sequence[str]] = None,
                 title: str = "Voxel Models",
                 description: str = "",
                 links: Sequence[Tuple[str, str]] = ()) -> None:
    """Writes the HTML viewer of the given voxel point clouds.

    Args:
        ply_paths: The paths of the PLY point clouds.
        output_path: The path of the output HTML file.
        names: The names of the models shown in the viewer (one per point
            cloud), default the file names.
        title: The title of the page.
        description: A short text shown below the title.
        links: The (text, url) pairs of the links shown below the title
            (e.g. to the source code).

    Raises:
        InputError: If the number of names does not match the models.
    """

    if names is not None and len(names) != len(ply_paths):
        raise InputError(f"{len(names)} names given for "
                         f"{len(ply_paths)} models")
    names = names or [None] * len(ply_paths)
    models = [ load_model(path, name) for path, name in zip(ply_paths, names) ]

    # json embedded in a <script> element: "</" must not appear in it
    payload = json.dumps(models).replace("</", "<\\/")
    intro = " ".join(
        [html.escape(description)] +
        [f'<a href="{html.escape(url)}">{html.escape(text)}</a>'
         for text, url in links])
    page = (_TEMPLATE.replace("__TITLE__", html.escape(title))
                     .replace("__INTRO__", intro)
                     .replace("__MODELS__", payload))

    parent = os.path.dirname(output_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(page)


_TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
  :root {
    --bg: #f3f5f8; --surface: #ffffff; --fg: #18202c; --muted: #5b6678;
    --rule: #d8dee7; --stage: #e4e9f0; --guide: #9aa6b8;
    --accent: #f2c200; --on-accent: #1d1700; --focus: #2f6fd6;
    --font: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
    --mono: ui-monospace, "SFMono-Regular", Menlo, Consolas, monospace;
  }
  @media (prefers-color-scheme: dark) {
    :root {
      --bg: #0f131a; --surface: #161b24; --fg: #e4e8ef; --muted: #97a2b4;
      --rule: #273040; --stage: #0a0d12; --guide: #3d4a5e; --focus: #7aa7ff;
      color-scheme: dark;
    }
  }
  * { box-sizing: border-box; }
  html, body { margin: 0; }
  body { background: var(--bg); color: var(--fg); font: 15px/1.5 var(--font); }
  .page { max-width: 1180px; margin: 0 auto; padding: 24px 16px 32px;
          display: grid; gap: 16px; }
  h1 { margin: 0; font-size: 1.6rem; line-height: 1.2; }
  .intro { margin: 6px 0 0; color: var(--muted); max-width: 70ch; }
  .intro:empty { display: none; }
  .intro a { color: var(--fg); margin-left: 0.4em; }
  .picker { display: flex; flex-wrap: wrap; gap: 8px; }
  button { font: 500 0.9rem/1 var(--font); color: var(--fg);
           background: var(--surface); border: 1px solid var(--rule);
           cursor: pointer; }
  button:focus-visible { outline: 2px solid var(--focus); outline-offset: 2px; }
  .picker button { border-radius: 999px; padding: 9px 15px; }
  .picker button[aria-selected="true"] { background: var(--accent);
           border-color: var(--accent); color: var(--on-accent); }
  .viewer { display: grid; grid-template-columns: minmax(0, 1fr) 260px;
            gap: 16px; align-items: start; }
  @media (max-width: 800px) { .viewer { grid-template-columns: minmax(0, 1fr); } }
  .stage { position: relative; background: var(--stage); border-radius: 12px;
           overflow: hidden; aspect-ratio: 4 / 3; max-height: 78vh;
           width: 100%; touch-action: none; }
  canvas { display: block; width: 100%; height: 100%; cursor: grab; }
  canvas:active { cursor: grabbing; }
  .bar { position: absolute; left: 12px; right: 12px; bottom: 12px;
         display: flex; flex-wrap: wrap; gap: 8px; align-items: center;
         justify-content: space-between; pointer-events: none; }
  .hint { font-size: 0.78rem; color: var(--muted); }
  .bar .buttons { display: flex; gap: 6px; pointer-events: auto; }
  .bar button, .bar a { border-radius: 8px; padding: 8px 11px; font-size: 0.82rem; }
  .bar a { font: 500 0.82rem/1 var(--font); color: var(--fg); text-decoration: none;
           background: var(--surface); border: 1px solid var(--rule); }
  .bar a:focus-visible { outline: 2px solid var(--focus); outline-offset: 2px; }
  .bar button[aria-pressed="true"] { border-color: var(--accent);
           box-shadow: inset 0 -2px 0 var(--accent); }
  aside { background: var(--surface); border: 1px solid var(--rule);
          border-radius: 12px; padding: 16px; }
  aside h2 { margin: 0 0 12px; font-size: 1.15rem; }
  dl { margin: 0; display: grid; grid-template-columns: auto 1fr; gap: 8px 12px;
       font-size: 0.88rem; }
  dt { color: var(--muted); text-transform: uppercase; letter-spacing: 0.06em;
       font-size: 0.7rem; align-self: center; }
  dd { margin: 0; text-align: right; font-family: var(--mono);
       font-variant-numeric: tabular-nums; }
  .error { padding: 24px; color: var(--muted); }
  /* embedded in another page (?embed): only the 3D view, filling the frame */
  #full { display: none; }
  body.embed { background: var(--stage); }
  body.embed header, body.embed aside { display: none; }
  body.embed .page, body.embed .viewer { display: block; padding: 0; max-width: none; }
  body.embed .stage { position: fixed; inset: 0; border-radius: 0; aspect-ratio: auto;
           max-height: none; touch-action: pan-y; }
  body.embed .picker { position: fixed; top: 10px; left: 10px; right: 10px; z-index: 1; gap: 6px; }
  body.embed .picker button { padding: 7px 12px; font-size: 0.82rem; }
  body.embed #full { display: inline-block; }
  @media (max-width: 560px) { body.embed .hint { display: none; } }
</style>
</head>
<body>
<div class="page">
  <header>
    <h1>__TITLE__</h1>
    <p class="intro">__INTRO__</p>
  </header>
  <div class="picker" id="picker" role="tablist" aria-label="Model"></div>
  <div class="viewer">
    <div class="stage" id="stage">
      <canvas id="canvas"></canvas>
      <div class="bar">
        <span class="hint">Drag to orbit · scroll or pinch to zoom · right-drag or shift-drag to pan · double-click to reset</span>
        <div class="buttons">
          <button id="spin" type="button" aria-pressed="true">Spin</button>
          <button id="guides" type="button" aria-pressed="true">Turntable</button>
          <button id="reset" type="button">Reset view</button>
          <a id="full" target="_top">Full view</a>
        </div>
      </div>
    </div>
    <aside aria-live="polite">
      <h2 id="name"></h2>
      <dl>
        <dt>Voxels</dt><dd id="s-voxels"></dd>
        <dt>On surface</dt><dd id="s-surface"></dd>
        <dt>Voxel size</dt><dd id="s-voxel"></dd>
        <dt>Width (x)</dt><dd id="s-w"></dd>
        <dt>Depth (y)</dt><dd id="s-d"></dd>
        <dt>Height (z)</dt><dd id="s-h"></dd>
      </dl>
    </aside>
  </div>
</div>

<script id="models" type="application/json">__MODELS__</script>
<script>
"use strict";
const MODELS = JSON.parse(document.getElementById("models").textContent);
const params = new URLSearchParams(location.search);
const embed = params.has("embed");
if (embed) {
  document.body.classList.add("embed");
  document.querySelector(".hint").textContent =
    "Drag to orbit · ctrl + scroll or pinch to zoom · double-click to reset";
}

// faces of a voxel (offsets from its minimum corner), in the bit order of
// the face mask: +x, -x, +y, -y, +z, -z (marker frame, z pointing up)
const FACES = [
  [[1,0,0],[1,1,0],[1,1,1],[1,0,1]],
  [[0,0,0],[0,0,1],[0,1,1],[0,1,0]],
  [[0,1,0],[0,1,1],[1,1,1],[1,1,0]],
  [[0,0,0],[1,0,0],[1,0,1],[0,0,1]],
  [[0,0,1],[1,0,1],[1,1,1],[0,1,1]],
  [[0,0,0],[0,1,0],[1,1,0],[1,0,0]],
];
const SHADE = [0.86, 0.86, 0.74, 0.74, 1.0, 0.56];

const canvas = document.getElementById("canvas");
const gl = canvas.getContext("webgl", { antialias: true });
if (!gl) {
  document.getElementById("stage").innerHTML =
    '<p class="error">This browser cannot display WebGL content.</p>';
  throw new Error("WebGL not available");
}

// ---- shaders: vertex colors, no lighting (the shading is baked) ----------
function shader(type, source) {
  const s = gl.createShader(type);
  gl.shaderSource(s, source);
  gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
  return s;
}
const program = gl.createProgram();
gl.attachShader(program, shader(gl.VERTEX_SHADER, `
  attribute vec3 position;
  attribute vec3 color;
  uniform mat4 mvp;
  varying vec3 vColor;
  void main() { vColor = color; gl_Position = mvp * vec4(position, 1.0); }`));
gl.attachShader(program, shader(gl.FRAGMENT_SHADER, `
  precision mediump float;
  varying vec3 vColor;
  void main() { gl_FragColor = vec4(vColor, 1.0); }`));
gl.linkProgram(program);
gl.useProgram(program);
const aPosition = gl.getAttribLocation(program, "position");
const aColor = gl.getAttribLocation(program, "color");
const uMvp = gl.getUniformLocation(program, "mvp");
gl.enable(gl.DEPTH_TEST);

function buffer(data) {
  const b = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, b);
  gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
  return b;
}

// ---- model geometry: two triangles per exposed face ----------------------
function buildModel(model) {
  const bin = atob(model.data);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  const view = new DataView(bytes.buffer);
  const n = bytes.length / 10;

  let faces = 0;
  for (let v = 0; v < n; v++) {
    let m = bytes[v * 10 + 9];
    while (m) { faces += m & 1; m >>= 1; }
  }
  const positions = new Float32Array(faces * 18);
  const colors = new Float32Array(faces * 18);
  const [ox, oy, oz] = model.origin;
  const vs = model.voxelSize;
  const min = [Infinity, Infinity, Infinity], max = [-Infinity, -Infinity, -Infinity];
  let p = 0;
  for (let v = 0; v < n; v++) {
    const o = v * 10;
    const i = view.getUint16(o, true), j = view.getUint16(o + 2, true), k = view.getUint16(o + 4, true);
    const r = bytes[o + 6] / 255, g = bytes[o + 7] / 255, b = bytes[o + 8] / 255;
    const mask = bytes[o + 9];
    for (let d = 0; d < 6; d++) {
      if (!(mask & (1 << d))) continue;
      const s = SHADE[d];
      for (const c of [0, 1, 2, 0, 2, 3]) {
        const [dx, dy, dz] = FACES[d][c];
        const x = ox + (i + dx) * vs, y = oy + (j + dy) * vs, z = oz + (k + dz) * vs;
        positions[p] = x; positions[p + 1] = y; positions[p + 2] = z;
        colors[p] = r * s; colors[p + 1] = g * s; colors[p + 2] = b * s;
        if (x < min[0]) min[0] = x; if (y < min[1]) min[1] = y; if (z < min[2]) min[2] = z;
        if (x > max[0]) max[0] = x; if (y > max[1]) max[1] = y; if (z > max[2]) max[2] = z;
        p += 3;
      }
    }
  }
  return { position: buffer(positions), color: buffer(colors), count: faces * 6,
           center: min.map((m, a) => (m + max[a]) / 2),
           radius: Math.hypot(max[0] - min[0], max[1] - min[1], max[2] - min[2]) / 2 };
}

// ---- turntable guides: the marker (z = 0) and the cup under the object ----
function buildGuides() {
  const pts = [];
  const seg = (a, b) => pts.push(...a, ...b);
  const ring = (r, z, n = 96) => {
    for (let i = 0; i < n; i++) {
      const a0 = (i / n) * 2 * Math.PI, a1 = ((i + 1) / n) * 2 * Math.PI;
      seg([r * Math.cos(a0), r * Math.sin(a0), z], [r * Math.cos(a1), r * Math.sin(a1), z]);
    }
  };
  ring(98, 0);                                  // outer edge of the marker
  for (let i = 0; i < 24; i++) {                // one line per mark
    const a = (-15 * i * Math.PI) / 180;
    seg([70 * Math.cos(a), 70 * Math.sin(a), 0], [98 * Math.cos(a), 98 * Math.sin(a), 0]);
  }
  ring(36, 0); ring(30, 87);                    // cup: bottom and top
  for (let i = 0; i < 8; i++) {
    const a = (i / 8) * 2 * Math.PI;
    seg([36 * Math.cos(a), 36 * Math.sin(a), 0], [30 * Math.cos(a), 30 * Math.sin(a), 87]);
  }
  return { position: buffer(new Float32Array(pts)), count: pts.length / 3 };
}
const guides = buildGuides();

// ---- camera: orbit around a target, z up -------------------------------
const cam = { az: 0.6, el: 0.38, dist: 300, target: [0, 0, 120], fov: 0.55 };
let home = null;

function perspective(fovy, aspect, near, far) {
  const f = 1 / Math.tan(fovy / 2), nf = 1 / (near - far);
  return [f / aspect, 0, 0, 0, 0, f, 0, 0, 0, 0, (far + near) * nf, -1, 0, 0, 2 * far * near * nf, 0];
}
const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const norm = (a) => { const l = Math.hypot(...a) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };
function eye() {
  const c = Math.cos(cam.el);
  return [cam.target[0] + cam.dist * c * Math.cos(cam.az),
          cam.target[1] + cam.dist * c * Math.sin(cam.az),
          cam.target[2] + cam.dist * Math.sin(cam.el)];
}
function basis() {
  const f = norm(sub(cam.target, eye()));
  const r = norm(cross(f, [0, 0, 1]));
  return { f, r, u: cross(r, f) };
}
function lookAt(e) {
  const { f, r, u } = basis();
  return [r[0], u[0], -f[0], 0, r[1], u[1], -f[1], 0, r[2], u[2], -f[2], 0,
          -dot(r, e), -dot(u, e), dot(f, e), 1];
}
function multiply(a, b) {
  const out = new Array(16);
  for (let c = 0; c < 4; c++)
    for (let r = 0; r < 4; r++) {
      let s = 0;
      for (let k = 0; k < 4; k++) s += a[k * 4 + r] * b[c * 4 + k];
      out[c * 4 + r] = s;
    }
  return out;
}

// ---- state ---------------------------------------------------------------
const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
let spinning = !reduceMotion, showGuides = true, current = null;
const built = new Map();
const spinBtn = document.getElementById("spin");
const guidesBtn = document.getElementById("guides");
spinBtn.setAttribute("aria-pressed", String(spinning));

function resetView() {
  if (!home) return;
  Object.assign(cam, { az: home.az, el: home.el, dist: home.dist, target: home.target.slice() });
}

const fmt = (x, d = 0) => Number(x).toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d });
function select(index) {
  const model = MODELS[index];
  if (!built.has(index)) built.set(index, buildModel(model));
  current = built.get(index);
  document.querySelectorAll("#picker button").forEach((b, i) => {
    b.setAttribute("aria-selected", String(i === index));
    b.tabIndex = i === index ? 0 : -1;
  });
  document.getElementById("name").textContent = model.name;
  document.getElementById("s-voxels").textContent = fmt(model.voxels);
  document.getElementById("s-surface").textContent = fmt(model.surface);
  document.getElementById("s-voxel").textContent = fmt(model.voxelSize, 2) + " mm";
  document.getElementById("s-w").textContent = fmt(model.size[0]) + " mm";
  document.getElementById("s-d").textContent = fmt(model.size[1]) + " mm";
  document.getElementById("s-h").textContent = fmt(model.size[2]) + " mm";
  document.getElementById("full").href =
    location.pathname + (index ? "?model=" + index : "");
  home = { az: 0.6, el: 0.38, dist: current.radius / Math.sin(cam.fov / 2) * 1.15,
           target: current.center.slice() };
  resetView();
}

const picker = document.getElementById("picker");
MODELS.forEach((model, i) => {
  const b = document.createElement("button");
  b.type = "button";
  b.setAttribute("role", "tab");
  b.textContent = model.name;
  b.addEventListener("click", () => select(i));
  b.addEventListener("keydown", (e) => {
    if (e.key !== "ArrowRight" && e.key !== "ArrowLeft") return;
    const next = (i + (e.key === "ArrowRight" ? 1 : MODELS.length - 1)) % MODELS.length;
    select(next);
    picker.children[next].focus();
  });
  picker.appendChild(b);
});
if (MODELS.length < 2) picker.hidden = true;

spinBtn.addEventListener("click", () => {
  spinning = !spinning;
  spinBtn.setAttribute("aria-pressed", String(spinning));
});
guidesBtn.addEventListener("click", () => {
  showGuides = !showGuides;
  guidesBtn.setAttribute("aria-pressed", String(showGuides));
});
document.getElementById("reset").addEventListener("click", resetView);

// ---- pointer controls ----------------------------------------------------
const pointers = new Map();
let pinch = null;
canvas.addEventListener("contextmenu", (e) => e.preventDefault());
canvas.addEventListener("pointerdown", (e) => {
  canvas.setPointerCapture(e.pointerId);
  pointers.set(e.pointerId, { x: e.clientX, y: e.clientY, pan: e.button === 2 || e.shiftKey });
});
canvas.addEventListener("pointermove", (e) => {
  const p = pointers.get(e.pointerId);
  if (!p) return;
  const dx = e.clientX - p.x, dy = e.clientY - p.y;
  p.x = e.clientX; p.y = e.clientY;
  if (pointers.size === 2) {
    const [a, b] = [...pointers.values()];
    const d = Math.hypot(a.x - b.x, a.y - b.y);
    if (pinch) cam.dist *= pinch / d;
    pinch = d;
    return;
  }
  if (p.pan) {
    const { r, u } = basis();
    const scale = cam.dist * 2 * Math.tan(cam.fov / 2) / canvas.clientHeight;
    for (let a = 0; a < 3; a++) cam.target[a] += (-dx * r[a] + dy * u[a]) * scale;
  } else {
    cam.az -= dx * 0.008;
    cam.el = Math.max(-1.5, Math.min(1.5, cam.el + dy * 0.008));
  }
});
const release = (e) => { pointers.delete(e.pointerId); pinch = null; };
canvas.addEventListener("pointerup", release);
canvas.addEventListener("pointercancel", release);
canvas.addEventListener("wheel", (e) => {
  // when embedded, plain scrolling scrolls the page (trackpad pinch sets ctrlKey)
  if (embed && !e.ctrlKey && !e.metaKey) return;
  e.preventDefault();
  cam.dist *= Math.exp(e.deltaY * 0.001);
}, { passive: false });
canvas.addEventListener("dblclick", resetView);

// ---- rendering -----------------------------------------------------------
function cssColor(name) {
  const v = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  const h = v.replace("#", "");
  return [0, 2, 4].map((i) => parseInt(h.substr(i, 2), 16) / 255);
}
let last = performance.now(), visible = true, running = true;
function draw(now) {
  if (!visible) { running = false; return; }
  const dt = Math.min(0.1, (now - last) / 1000);
  last = now;
  if (spinning && pointers.size === 0) cam.az += dt * 0.45;

  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = Math.round(canvas.clientWidth * dpr), h = Math.round(canvas.clientHeight * dpr);
  if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
  gl.viewport(0, 0, w, h);
  const bg = cssColor("--stage");
  gl.clearColor(bg[0], bg[1], bg[2], 1);
  gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

  const near = Math.max(0.5, cam.dist / 100);
  const mvp = multiply(perspective(cam.fov, w / Math.max(1, h), near, cam.dist * 20), lookAt(eye()));
  gl.uniformMatrix4fv(uMvp, false, new Float32Array(mvp));

  if (current) {
    gl.bindBuffer(gl.ARRAY_BUFFER, current.position);
    gl.enableVertexAttribArray(aPosition);
    gl.vertexAttribPointer(aPosition, 3, gl.FLOAT, false, 0, 0);
    gl.bindBuffer(gl.ARRAY_BUFFER, current.color);
    gl.enableVertexAttribArray(aColor);
    gl.vertexAttribPointer(aColor, 3, gl.FLOAT, false, 0, 0);
    gl.drawArrays(gl.TRIANGLES, 0, current.count);
  }
  if (showGuides) {
    gl.bindBuffer(gl.ARRAY_BUFFER, guides.position);
    gl.vertexAttribPointer(aPosition, 3, gl.FLOAT, false, 0, 0);
    gl.disableVertexAttribArray(aColor);
    gl.vertexAttrib3f(aColor, ...cssColor("--guide"));
    gl.drawArrays(gl.LINES, 0, guides.count);
  }
  requestAnimationFrame(draw);
}

// stop rendering while the view is scrolled out of sight
if ("IntersectionObserver" in window) {
  new IntersectionObserver((entries) => {
    visible = entries[entries.length - 1].isIntersecting;
    if (visible && !running) {
      running = true;
      last = performance.now();
      requestAnimationFrame(draw);
    }
  }).observe(canvas);
}

select(Math.min(MODELS.length - 1, Math.max(0, parseInt(params.get("model"), 10) || 0)));
requestAnimationFrame(draw);
</script>
</body>
</html>
"""
