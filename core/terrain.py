"""
Loads an 8-bit RAW heightmap (or generates a synthetic one) and builds
a triangulated mesh suitable for rendering with glDrawElements.

The mesh is stored in NumPy arrays and uploaded to OpenGL Vertex Buffer
Objects (VBOs) for efficient rendering.

Heightmap format
----------------
  • Raw 8-bit grayscale, row-major, width × height bytes.
  • If the file has a .raw extension, width and height must be known
    (either passed explicitly or inferred from file size as a square).
  • PNG / BMP / etc. are also accepted via cv2.imread (grayscale).
"""

import os
import math
import numpy as np
import cv2  # pyright: ignore[reportMissingImports]
from OpenGL.GL import *
from OpenGL.arrays import vbo as glvbo


class Terrain:
    """
    Stores and renders a triangulated height-field terrain.

    Attributes
    ----------
    vertices   : (N, 3) float32 – world-space XYZ of each vertex
    normals    : (N, 3) float32 – per-vertex averaged face normals
    indices    : (M, 3) uint32  – triangle face indices
    width, depth : grid resolution in vertices
    scale_xz   : horizontal spacing between grid vertices (world units)
    scale_y    : vertical scale applied to [0,1] heightmap values
    """

    def __init__(self,
                 heightmap_path: str = None,
                 grid_w: int = 128,
                 grid_d: int = 128,
                 scale_xz: float = 0.25,
                 scale_y: float = 8.0,
                 raw_width: int = None,
                 raw_height: int = None):
        self.scale_xz = scale_xz
        self.scale_y  = scale_y
        if heightmap_path is not None and not os.path.isfile(heightmap_path):
            raise FileNotFoundError(f"Heightmap not found: {heightmap_path}")
        self.heightmap_path: str | None = heightmap_path

        hmap = self._load_heightmap(heightmap_path, grid_w, grid_d,
                                    raw_width, raw_height)
        self.depth, self.width = hmap.shape   # rows=depth, cols=width

        self.vertices  = self._build_vertices(hmap)
        self.normals   = self._compute_normals()
        self.indices   = self._build_indices()
        self.colors    = self._build_colors(hmap)

        self._vbo_vertices = None
        self._vbo_normals  = None
        self._vbo_colors   = None
        self._ibo          = None
        self._upload_to_gpu()

    # heightmap loading

    def _load_heightmap(self, path, grid_w, grid_d,
                        raw_width, raw_height) -> np.ndarray:
        """Return a float [0,1] array of shape (depth, width)."""
        if path is None:
            return self._synthetic(grid_w, grid_d)

        ext = os.path.splitext(path)[1].lower()

        if ext == ".raw":
            data = np.fromfile(path, dtype=np.uint8)
            w = raw_width  or math.isqrt(data.size)
            h = raw_height or (data.size // w if w else 0)
            if w < 2 or h < 2 or w * h != data.size:
                raise ValueError(
                    f"RAW heightmap {path} has {data.size} bytes, which is not "
                    f"a square grid.")
            hmap = data[:w*h].reshape(h, w).astype(np.float32) / 255.0
        else:
            img  = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                raise ValueError(f"Cannot read heightmap image: {path}")
            hmap = img.astype(np.float32) / 255.0

        # Optionally downsample large heightmaps
        max_dim = 256
        if hmap.shape[0] > max_dim or hmap.shape[1] > max_dim:
            hmap = cv2.resize(hmap, (min(hmap.shape[1], max_dim),
                                     min(hmap.shape[0], max_dim)))
        return hmap

    @staticmethod
    def _synthetic(w: int, d: int) -> np.ndarray:
        """Generate a smooth procedural heightmap using trig functions."""
        x = np.linspace(0, 4 * math.pi, w)
        z = np.linspace(0, 4 * math.pi, d)
        xx, zz = np.meshgrid(x, z)
        h  = 0.4 * np.sin(xx * 0.8) * np.cos(zz * 0.6)
        h += 0.2 * np.sin(xx * 1.7 + 0.5) * np.sin(zz * 1.3)
        h += 0.1 * np.cos(xx * 3.0) * np.sin(zz * 2.5)
        h  = (h - h.min()) / (h.max() - h.min() + 1e-8)
        return h.astype(np.float32)

    # mesh construction

    def _build_vertices(self, hmap: np.ndarray) -> np.ndarray:
        """Return (depth*width, 3) float32 vertex positions."""
        d, w = hmap.shape
        # Centre the terrain on the origin
        offset_x = (w - 1) * self.scale_xz * 0.5
        offset_z = (d - 1) * self.scale_xz * 0.5

        rows = np.arange(d, dtype=np.float32)
        cols = np.arange(w, dtype=np.float32)
        zz, xx = np.meshgrid(rows, cols, indexing='ij')   # (d, w)

        X = xx * self.scale_xz - offset_x
        Y = hmap * self.scale_y
        Z = zz * self.scale_xz - offset_z

        verts = np.stack([X, Y, Z], axis=-1).reshape(-1, 3)
        return verts.astype(np.float32)

    def _build_indices(self) -> np.ndarray:
        """Return (num_faces*2, 3) uint32 triangle index array."""
        d, w = self.depth, self.width
        # For each quad (r,c) → 2 triangles
        rows = np.arange(d - 1, dtype=np.uint32)
        cols = np.arange(w - 1, dtype=np.uint32)
        rr, cc = np.meshgrid(rows, cols, indexing='ij')

        tl = rr * w + cc
        tr = tl + 1
        bl = tl + w
        br = bl + 1

        tri1 = np.stack([tl, bl, tr], axis=-1).reshape(-1, 3)
        tri2 = np.stack([tr, bl, br], axis=-1).reshape(-1, 3)
        return np.concatenate([tri1, tri2], axis=0).astype(np.uint32)

    def _compute_normals(self) -> np.ndarray:
        """Compute smooth (per-vertex averaged) normals."""
        verts   = self.vertices
        indices = self._build_indices()
        normals = np.zeros_like(verts)

        v0 = verts[indices[:, 0]]
        v1 = verts[indices[:, 1]]
        v2 = verts[indices[:, 2]]
        face_n = np.cross(v1 - v0, v2 - v0)
        # Accumulate face normals to vertex normals
        for i in range(3):
            np.add.at(normals, indices[:, i], face_n)
        # Normalise
        norms = np.linalg.norm(normals, axis=1, keepdims=True)
        normals /= (norms + 1e-8)
        return normals.astype(np.float32)

    def _build_colors(self, hmap: np.ndarray) -> np.ndarray:
        """Assign terrain colors by height (sand→grass→rock→snow)."""
        h = hmap.flatten()
        colors = np.zeros((len(h), 3), dtype=np.float32)

        # Sand (low)
        m = h < 0.2
        colors[m] = [0.76, 0.70, 0.50]
        # Grass
        m = (h >= 0.2) & (h < 0.5)
        t = (h[m] - 0.2) / 0.3
        colors[m] = np.outer(1-t, [0.30, 0.55, 0.20]) + np.outer(t, [0.25, 0.45, 0.20])
        # Rock
        m = (h >= 0.5) & (h < 0.75)
        t = (h[m] - 0.5) / 0.25
        colors[m] = np.outer(1-t, [0.50, 0.45, 0.35]) + np.outer(t, [0.60, 0.58, 0.55])
        # Snow
        m = h >= 0.75
        t = np.clip((h[m] - 0.75) / 0.25, 0, 1)
        colors[m] = np.outer(1-t, [0.75, 0.73, 0.70]) + np.outer(t, [1.0, 1.0, 1.0])

        return colors.astype(np.float32)

    # GPU upload

    def _upload_to_gpu(self):
        self._vbo_vertices = glGenBuffers(1)
        glBindBuffer(GL_ARRAY_BUFFER, self._vbo_vertices)
        glBufferData(GL_ARRAY_BUFFER, self.vertices.nbytes,
                     self.vertices, GL_STATIC_DRAW)

        self._vbo_normals = glGenBuffers(1)
        glBindBuffer(GL_ARRAY_BUFFER, self._vbo_normals)
        glBufferData(GL_ARRAY_BUFFER, self.normals.nbytes,
                     self.normals, GL_STATIC_DRAW)

        self._vbo_colors = glGenBuffers(1)
        glBindBuffer(GL_ARRAY_BUFFER, self._vbo_colors)
        glBufferData(GL_ARRAY_BUFFER, self.colors.nbytes,
                     self.colors, GL_STATIC_DRAW)

        self._ibo = glGenBuffers(1)
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, self._ibo)
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, self.indices.nbytes,
                     self.indices, GL_STATIC_DRAW)

        glBindBuffer(GL_ARRAY_BUFFER, 0)
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0)

    # rendering

    def draw(self, wireframe: bool = False):
        """Render the terrain mesh using VBO / IBO."""
        glEnableClientState(GL_VERTEX_ARRAY)
        glEnableClientState(GL_NORMAL_ARRAY)
        glEnableClientState(GL_COLOR_ARRAY)

        glBindBuffer(GL_ARRAY_BUFFER, self._vbo_vertices)
        glVertexPointer(3, GL_FLOAT, 0, None)

        glBindBuffer(GL_ARRAY_BUFFER, self._vbo_normals)
        glNormalPointer(GL_FLOAT, 0, None)

        glBindBuffer(GL_ARRAY_BUFFER, self._vbo_colors)
        glColorPointer(3, GL_FLOAT, 0, None)

        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, self._ibo)

        mode = GL_LINE_STRIP if wireframe else GL_TRIANGLES
        glDrawElements(mode, self.indices.size, GL_UNSIGNED_INT, None)

        glDisableClientState(GL_VERTEX_ARRAY)
        glDisableClientState(GL_NORMAL_ARRAY)
        glDisableClientState(GL_COLOR_ARRAY)
        glBindBuffer(GL_ARRAY_BUFFER, 0)
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0)

    # picking helpers

    def draw_for_picking(self):
        """Render using unique face colors for color-picking."""
        glEnableClientState(GL_VERTEX_ARRAY)
        glBindBuffer(GL_ARRAY_BUFFER, self._vbo_vertices)
        glVertexPointer(3, GL_FLOAT, 0, None)
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, self._ibo)

        num_faces = len(self.indices)
        for i, tri in enumerate(self.indices):
            # Encode face index into RGB (supports up to 16 M faces)
            r = (i & 0xFF)        / 255.0
            g = ((i >> 8) & 0xFF) / 255.0
            b = ((i >> 16)& 0xFF) / 255.0
            glColor3f(r, g, b)
            glDrawElements(GL_TRIANGLES, 3, GL_UNSIGNED_INT,
                           ctypes.c_void_p(i * 3 * 4))

        glDisableClientState(GL_VERTEX_ARRAY)
        glBindBuffer(GL_ARRAY_BUFFER, 0)
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0)

    def get_face_center(self, face_index: int) -> np.ndarray:
        """Return the 3D centroid of a given triangle face."""
        if face_index < 0 or face_index >= len(self.indices):
            return np.zeros(3)
        tri = self.indices[face_index]
        return self.vertices[tri].mean(axis=0)

    def get_vertex_at_grid(self, row: int, col: int) -> np.ndarray:
        idx = row * self.width + col
        return self.vertices[idx]

    # utility

    def center(self) -> np.ndarray:
        return self.vertices.mean(axis=0)

    def bbox(self):
        mn = self.vertices.min(axis=0)
        mx = self.vertices.max(axis=0)
        return mn, mx


import ctypes
