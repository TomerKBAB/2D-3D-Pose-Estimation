# Terrain Map Building Code Flow

This document explains the end-to-end map-building flow in the project. In this system, "map building" means constructing a 3D terrain mesh from a heightmap and preparing it for rendering and interaction (including picking and pose estimation).

## High-Level Flow

1. **Application bootstraps core systems**
   - `main.py` initializes GLFW and creates an `App` instance.
   - Optional CLI argument is forwarded as `HEIGHTMAP_PATH`.
   - `App` instantiates `Terrain`, `Camera`, `Recorder`, `Picker`, and `Renderer`.

2. **Heightmap is loaded (or generated)**
   - `Terrain._load_heightmap(...)` decides input source:
     - Use file from `heightmap_path` if valid.
     - If missing/invalid, generate a synthetic terrain map.
   - Supported formats:
     - `.raw` (8-bit grayscale bytes)
     - image formats via OpenCV (`png`, `bmp`, etc.)
   - Heights are normalized to `[0.0, 1.0]`.
   - Very large maps are downsampled (max dimension currently `256`).

3. **Heightmap is converted to world-space mesh**
   - `Terrain._build_vertices(...)`:
     - Builds grid coordinates using NumPy.
     - Maps grid to world-space `X, Y, Z`.
     - Uses `scale_xz` for spacing and `scale_y` for elevation.
     - Centers terrain around the origin.

4. **Mesh topology is generated**
   - `Terrain._build_indices()` triangulates each grid quad into 2 triangles.
   - Output is an index buffer with faces referencing the vertex array.

5. **Surface attributes are computed**
   - `Terrain._compute_normals()`:
     - Computes per-face normals (cross products).
     - Accumulates and normalizes per-vertex normals for smooth lighting.
   - `Terrain._build_colors(...)`:
     - Assigns per-vertex colors by height bands (sand -> grass -> rock -> snow).

6. **Data is uploaded to GPU buffers**
   - `Terrain._upload_to_gpu()` creates:
     - vertex VBO
     - normal VBO
     - color VBO
     - index buffer (IBO/EBO)
   - After this step, the map is render-ready and reused every frame.

7. **Runtime rendering and map usage**
   - `Renderer.render_global(...)` and `Renderer.render_camera_view(...)` call `terrain.draw()`.
   - The same mesh is used in both viewports.

8. **Picking reuses map geometry**
   - `Picker.pick(...)` calls `terrain.draw_for_picking()` into an off-screen FBO.
   - Each face is encoded by unique RGB color.
   - Pixel under cursor -> face index -> `Terrain.get_face_center(...)` for 3D point.
   - These 2D-3D correspondences later feed `solvePnP` pose estimation.

## Mermaid Flow Diagram

```mermaid
flowchart TD
    A[main.py startup] --> B[App.__init__]
    B --> C[Terrain.__init__]
    C --> D{Heightmap path valid?}
    D -- Yes --> E[Load RAW or image via OpenCV]
    D -- No --> F[Generate synthetic heightmap]
    E --> G[Normalize + optional downsample]
    F --> G
    G --> H[Build vertices]
    H --> I[Build triangle indices]
    I --> J[Compute normals]
    J --> K[Build colors]
    K --> L[Upload VBO/IBO to GPU]
    L --> M[Renderer draws terrain each frame]
    L --> N[Picker draw_for_picking in FBO]
    N --> O[Decode face index from pixel]
    O --> P[Get face center 3D point]
    P --> Q[Store 2D-3D correspondence]
    Q --> R[solvePnP / solvePnPRansac]
```

## Important Code Paths

### 1) App wires Terrain during startup

```python
# core/app.py
hmap_path = os.environ.get("HEIGHTMAP_PATH", None)
self.terrain  = Terrain(heightmap_path=hmap_path)
```

### 2) Heightmap load and fallback

```python
# core/terrain.py
def _load_heightmap(self, path, grid_w, grid_d, raw_width, raw_height):
    if path is None or not os.path.exists(path):
        return self._synthetic(grid_w, grid_d)
```

### 3) Vertex construction from heightmap

```python
# core/terrain.py
X = xx * self.scale_xz - offset_x
Y = hmap * self.scale_y
Z = zz * self.scale_xz - offset_z
verts = np.stack([X, Y, Z], axis=-1).reshape(-1, 3)
```

### 4) GPU upload for render-time reuse

```python
# core/terrain.py
self._vbo_vertices = glGenBuffers(1)
glBindBuffer(GL_ARRAY_BUFFER, self._vbo_vertices)
glBufferData(GL_ARRAY_BUFFER, self.vertices.nbytes, self.vertices, GL_STATIC_DRAW)
```

### 5) Picking from rendered face IDs

```python
# picking/picker.py
terrain.draw_for_picking()
pixel = glReadPixels(local_x, gl_y, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE)
face_idx = int(r) | (int(g) << 8) | (int(b) << 16)
pt3d = terrain.get_face_center(face_idx)
```

## Key Components

- **`main.py`**
  - Entry point, GLFW/window setup, event loop.
  - Passes optional heightmap path to the app.

- **`core/app.py`**
  - Central orchestrator.
  - Owns and coordinates `Terrain`, `Camera`, `Renderer`, `Picker`, `Recorder`.
  - Routes keyboard/mouse actions and per-frame render/update.

- **`core/terrain.py`**
  - Core map-building module.
  - Loads/synthesizes heightmap, builds mesh, computes normals/colors, uploads GPU buffers.
  - Exposes render and picking helpers (`draw`, `draw_for_picking`, `get_face_center`).

- **`ui/renderer.py`**
  - Renders terrain in both split-screen views.
  - Optional diff overlay for true vs estimated camera.

- **`picking/picker.py`**
  - Color-based face picking using an off-screen FBO.
  - Converts click to 3D map point.
  - Builds correspondences and computes pose via OpenCV PnP.

- **`utils/generate_heightmap.py`**
  - Utility script for generating synthetic `.raw` heightmaps for testing/input.

## Notes for Developers

- The map is effectively **rebuilt at app initialization**, not incrementally updated every frame.
- Runtime workload is mostly rendering and interaction on prebuilt GPU buffers.
- If dynamic terrain editing is needed in future, map flow would need a partial or full GPU re-upload path.
