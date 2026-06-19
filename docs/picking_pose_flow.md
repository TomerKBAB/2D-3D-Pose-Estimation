# Picking and Pose Estimation Flow

This document explains the runtime flow for **manual** point picking and camera pose estimation, starting from mouse click handling and ending with computed camera visualization.

## High-Level Flow

1. **User enters picking mode**
   - In `core/app.py`, pressing `P` toggles `AppMode.PICK`.
   - Current camera pose is copied to `picker.true_camera` for later comparison.

2. **Step 1 — Left-click in Camera View (2D)**
   - `App.on_mouse_button(...)` calls `_do_pick()` only in pick mode.
   - Cursor coordinates are converted from GLFW to OpenGL convention (`y` inverted).
   - If the click is inside `Renderer.camera_viewport`, `Picker.pick_2d(...)` stores a pending 2D point in OpenCV image coordinates (top-left origin, y-down).
   - A yellow cross marks the pending 2D point in Camera View.

3. **Step 2 — Left-click in Global View (3D)**
   - If the click is inside `Renderer.global_viewport` and a pending 2D point exists, `Picker.pick_3d(...)` runs.
   - FBO color-picking renders terrain from the **orbit camera** (`terrain.draw_for_picking()`).
   - `glReadPixels(...)` decodes the face index under the cursor.
   - `Terrain.get_face_center(face_idx)` returns the 3D world point.
   - Picker stores `{pt2d, pt3d}` in `self.picks`, adds a tracker pillar, and clears `pending_pt2d`.

4. **Pose is computed when requested (`C`)**
   - `App` calls `picker.compute_pose(vp_w, vp_h)`.
   - Requires at least 4 complete correspondences.
   - Builds camera intrinsics `K` from viewport dimensions + FOV.
   - Runs `cv2.solvePnPRansac(...)`, then fallback to `cv2.solvePnP(...)`.

5. **Estimated camera is constructed and visualized**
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
    U->>A: Left click in Camera View
    A->>R: Read camera_viewport
    A->>P: pick_2d(local_x, local_y)
    Note over P: pending_pt2d set
    U->>A: Left click in Global View
    A->>R: Read global_viewport
    A->>P: pick_3d(mouse, viewport, apply_global_camera)
    P->>P: Ensure FBO size
    P->>T: draw_for_picking (orbit camera)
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
pixel = glReadPixels(local_x, local_y, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE)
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
  - Routes Camera View clicks to `pick_2d` and Global View clicks to `pick_3d`.

- **`picking/picker.py`**
  - Owns pending 2D state, FBO-based Global View 3D picking, correspondence storage, and PnP solving.
  - Stores both `true_camera` and `computed_camera`.

- **`core/terrain.py`**
  - Provides `draw_for_picking()` and `get_face_center(...)`.
  - Supplies geometry needed for hit decoding and 3D point extraction.

- **`ui/renderer.py`**
  - Exposes `apply_global_camera()` for orbit-camera FBO picking.
  - Draws 2D markers, pick trackers in both viewports, computed camera glyph, and optional diff overlay.

## Practical Notes

- Picking quality depends on:
  - clear camera view,
  - well-distributed picked points,
  - accurate manual 2D–3D matching across viewports,
  - number of correspondences (more than 4 usually improves robustness).
- `solvePnPRansac` handles outliers better than plain iterative solve.
- The diff overlay is useful for visually validating estimated pose quality.
