# Picking and Pose Estimation Flow

This document explains the runtime flow for point picking and camera pose estimation, starting from mouse click handling and ending with computed camera visualization.

## High-Level Flow

1. **User enters picking mode**
   - In `core/app.py`, pressing `P` toggles `AppMode.PICK`.
   - Current camera pose is copied to `picker.true_camera` for later comparison.

2. **Left-click in camera viewport triggers pick**
   - `App.on_mouse_button(...)` calls `_do_pick()` only in pick mode.
   - Cursor coordinates are converted from GLFW to OpenGL convention (`y` inverted).
   - Camera viewport bounds are read from `Renderer.camera_viewport`.

3. **Picker validates click and prepares FBO**
   - `Picker.pick(...)` converts full-window coordinates to viewport-local coordinates.
   - If FBO size mismatches viewport, `_ensure_fbo(...)` recreates color+depth attachments.

4. **Terrain is rendered for face-ID picking**
   - Picker binds the off-screen FBO.
   - It renders terrain using `terrain.draw_for_picking()`:
     - each triangle face uses a unique RGB color encoding its index.
   - Lighting/textures are disabled to keep pure color IDs.

5. **Pixel under cursor is decoded**
   - `glReadPixels(...)` returns RGBA.
   - White (`255,255,255`) means no terrain hit.
   - Otherwise, `face_idx = r | (g << 8) | (b << 16)`.

6. **3D correspondence is created**
   - `Terrain.get_face_center(face_idx)` returns 3D world point.
   - 2D point is converted to OpenCV image coordinates (top-left origin, y-down).
   - Picker stores `{pt2d, pt3d}` in `self.picks` and adds tracker pillar point.

7. **Pose is computed when requested (`C`)**
   - `App` calls `picker.compute_pose(vp_w, vp_h)`.
   - Requires at least 4 correspondences.
   - Builds camera intrinsics `K` from viewport dimensions + FOV.
   - Runs `cv2.solvePnPRansac(...)`, then fallback to `cv2.solvePnP(...)`.

8. **Estimated camera is constructed and visualized**
   - `Camera.set_from_rvec_tvec(...)` builds pose from OpenCV output.
   - `picker.computed_camera` is rendered in global view as an orange/red glyph.
   - Optional diff overlay (`T`) compares true and computed camera renders.

## Mermaid Sequence Diagram

```mermaid
sequenceDiagram
    participant U as User
    participant A as App
    participant R as Renderer
    participant P as Picker
    participant T as Terrain
    participant CV as OpenCV

    U->>A: Press P (enter pick mode)
    A->>P: Save true_camera from current pose
    U->>A: Left click in camera view
    A->>R: Read camera_viewport
    A->>P: pick(mouse, viewport, terrain, camera)
    P->>P: Ensure FBO size
    P->>T: draw_for_picking()
    P->>P: glReadPixels(local_x, local_y)
    P->>T: get_face_center(face_idx)
    P->>P: Store 2D-3D correspondence
    U->>A: Press C
    A->>P: compute_pose(vp_w, vp_h)
    P->>CV: solvePnPRansac / solvePnP
    CV-->>P: rvec, tvec
    P->>P: Build computed_camera
    A->>R: Render global/camera views + overlays
```

## Core Code Snippets

### 1) Pick-mode toggle and true-camera snapshot

```python
# core/app.py
elif key == glfw.KEY_P:
    if self.mode == AppMode.PICK:
        self.mode = AppMode.NAVIGATE
    else:
        self.mode = AppMode.PICK
        self.picker.true_camera = Camera()
        self.picker.true_camera.set_pose(self.camera.get_pose())
```

### 2) Mouse click dispatch to picker

```python
# core/app.py
if button == glfw.MOUSE_BUTTON_LEFT and action == glfw.PRESS:
    if self.mode == AppMode.PICK:
        self._do_pick()
```

### 3) Face-index decode and 3D point retrieval

```python
# picking/picker.py
pixel = glReadPixels(local_x, gl_y, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE)
face_idx = int(r) | (int(g) << 8) | (int(b) << 16)
pt3d = terrain.get_face_center(face_idx)
```

### 4) Intrinsics and PnP solve

```python
# picking/picker.py
fx = fy = (viewport_h / 2.0) / np.tan(np.radians(self.fov_deg / 2.0))
K  = np.array([[fx, 0, cx],
               [0, fy, cy],
               [0,  0,  1]], dtype=np.float64)

success, rvec, tvec, inliers = cv2.solvePnPRansac(
    obj_pts, img_pts, K, dist,
    iterationsCount=200,
    reprojectionError=8.0,
    confidence=0.99,
)
```

## Key Components

- **`core/app.py`**
  - Input and mode controller (`NAVIGATE`, `PLAYBACK`, `PICK`).
  - Bridges mouse/keyboard events into picker and solver actions.

- **`picking/picker.py`**
  - Owns FBO-based picking, correspondence storage, and PnP solving.
  - Stores both `true_camera` and `computed_camera`.

- **`core/terrain.py`**
  - Provides `draw_for_picking()` and `get_face_center(...)`.
  - Supplies geometry needed for hit decoding and 3D point extraction.

- **`ui/renderer.py`**
  - Draws pick trackers in both viewports.
  - Renders computed camera glyph and optional diff overlay.

## Practical Notes

- Picking quality depends on:
  - clear camera view,
  - well-distributed picked points,
  - number of correspondences (more than 4 usually improves robustness).
- `solvePnPRansac` handles outliers better than plain iterative solve.
- The diff overlay is useful for visually validating estimated pose quality.
