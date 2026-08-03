# Implementation Report — 2D–3D Pose Estimation on Terrain

## 1. Overview

This project is an educational desktop application written in Python. It loads a
heightmap terrain into a 3D mesh, displays it in a split-screen OpenGL viewer, and
estimates camera pose from 2D–3D point correspondences using OpenCV Perspective-n-Point
(PnP). The left **Global View** shows an orbit (or drone-angle) overview; the right
**Camera View** renders from a user-controlled 6-DOF camera.

The entry point is `main.py`, which initializes GLFW, creates an OpenGL 2.1 context,
instantiates `App` from `core/app.py`, and runs the event/render loop. Three
independent workflows produce correspondences that all converge on the same PnP
pipeline: **manual picking** (Part B), **automatic sphere trackers** (Part C), and
**SIFT/ORB feature matching** (Part D). Part A adds pose recording and playback on
top of the navigation camera.

---

## 2. Project Layout

```
2D-3D-Pose-Estimation/
├── main.py                 Entry point (GLFW window + main loop)
├── requirements.txt        Python dependencies
├── flow_chart.pdf          Mode transition chart (reference)
├── maps/                   Sample PNG heightmaps
├── data/feature_maps/      Persisted SIFT landmark databases (JSON)
├── core/                   Application logic and scene objects
│   ├── app.py              Central controller, input routing, render loop
│   ├── app_state.py        Nine-state mode machine and control gating
│   ├── camera.py           6-DOF camera (quaternion math)
│   ├── terrain.py          Heightmap → triangulated mesh (VBO/IBO)
│   ├── recorder.py         Pose bookmarks, playback, path visualization
│   ├── feature_map.py      Landmark database for feature matching (Part D)
│   └── sphere_trackers.py  ID-colored 3D tracker spheres (Part C)
├── picking/
│   ├── picker.py           FBO color picking + solvePnP
│   └── feature_matcher.py  SIFT/ORB detection and descriptor matching
├── ui/
│   └── renderer.py         Dual viewports, HUD, diff overlay
└── utils/
    ├── gl_helpers.py       Lighting, grid, sky, HUD text
    ├── user_messages.py    Console + on-screen toast notifications
    └── generate_heightmap.py  Standalone CLI (not used at runtime)
```

---

## 3. Architecture and Pose Pipeline

### Subsystem diagram

```mermaid
flowchart TB
  main[main.py] --> app[App]
  app --> state[app_state]
  app --> terrain[Terrain]
  app --> camera[Camera]
  app --> recorder[Recorder]
  app --> picker[Picker]
  app --> spheres[SphereTrackers]
  app --> fmap[FeatureMap]
  app --> renderer[Renderer]
  picker --> fm[feature_matcher]
  fmap --> fm
  picker --> pnp[OpenCV solvePnP]
  renderer --> gl[gl_helpers]
```

`App` owns all subsystems and routes keyboard/mouse input through
`app_state.evaluate_control()`, which maps three runtime fields (`App.mode`,
`Recorder.state`, `FeaturePhase`) to nine chart states defined in `flow_chart.pdf`.
Each frame: `App.update()` handles held keys and toast expiry; `Renderer` draws the
Global View, Camera View, and HUD overlays.

### Unified pose pipeline

All three correspondence sources produce a list of `(pt2d, pt3d)` pairs (minimum
four required). The 2D point is in OpenCV image space (origin top-left, Y down); the
3D point is a terrain face centroid in world space (Y-up, right-handed).

```mermaid
flowchart LR
  src[Correspondences] --> compute[Picker.compute_pose]
  compute --> ransac[solvePnPRansac]
  ransac --> refine[solvePnPRefineLM]
  refine --> cam[Camera.set_from_rvec_tvec]
  cam --> vis[Frustums and diff overlay]
```

1. **Correspondences** — manual clicks, color-buffer sphere IDs, or SIFT descriptor matches.
2. **`Picker.compute_pose()`** — builds pinhole intrinsics `K` from viewport size and 60° FOV; runs `cv2.solvePnPRansac` (200 iterations, 8 px threshold, 99% confidence).
3. **`cv2.solvePnPRefineLM`** — Levenberg–Marquardt refinement on RANSAC inliers.
4. **`Camera.set_from_rvec_tvec()`** — converts OpenCV `rvec`/`tvec` back to the internal quaternion pose, including GL↔CV axis correction.

**Coordinate bridges:** GLFW cursor Y is converted to OpenGL bottom-left before
`glReadPixels`; pick coordinates are then mapped to OpenCV image space for `pt2d`.
`Camera` stores orientation as a unit quaternion with Y-up forward motion on the XZ plane.

---

## 4. Modules and Major Functions

### 4.1 `main.py`

| Symbol | Purpose |
|--------|---------|
| `main()` | GLFW init, 1400×700 window, OpenGL 2.1 context, callback registration, poll/render loop |
| CLI `<heightmap>` | Sets `HEIGHTMAP_PATH` environment variable consumed by `Terrain` |

### 4.2 `core/`

| Symbol | Purpose |
|--------|---------|
| **`App`** (`app.py`) | Wires subsystems; handles input, mode transitions, and per-frame update/render |
| `AppMode` | `NAVIGATE`, `TRACKERS`, `PLAYBACK`, `PICK` |
| `FeaturePhase` | `OFF`, `PRE`, `RUN` for feature-matching sub-mode |
| `_do_pick()` | Mouse picking in Camera/Global views (manual and feature PRE) |
| `_capture_tracker_frame()` | Auto sphere pick + PnP on **B** in Trackers mode |
| `_capture_feature_frame()` | Descriptor match + PnP on **B** in Feature RUN |
| `_register_feature_view()` | Grabs Camera View RGB and detects features on **V** in PRE |
| **`composite_state()`** (`app_state.py`) | Maps runtime fields to one of nine chart states |
| `can_transition()` / `apply_transition()` | Validates mode switches per flow chart |
| `evaluate_control()` | Gates keyboard/mouse actions by state and runtime preconditions |
| `ControlContext` | Snapshot (pick count, diff active, etc.) passed to control evaluation |
| **`Camera`** (`camera.py`) | 6-DOF pose: position + quaternion; WASD/arrows movement |
| `get_pose()` / `set_pose()` | Snapshot/restore for recorder and playback |
| `set_from_rvec_tvec()` | Reconstruct pose from PnP output |
| **`Terrain`** (`terrain.py`) | Loads RAW/PNG heightmap or synthesizes noise; builds GPU mesh |
| `draw()` / `draw_for_picking()` | Shaded render vs per-face unique RGB for FBO picking |
| `get_face_center()` | Returns 3D centroid of a picked triangle |
| **`Recorder`** (`recorder.py`) | Stores navigation bookmarks and tracker/feature pose pairs |
| `bookmark()` | Saves current navigation pose during recording |
| `bookmark_tracker_pair()` / `bookmark_feature_pair()` | Stores true + computed poses per capture |
| `step_forward()` / `step_backward()` | Playback through navigation bookmarks |
| `step_tracker_*()` / `step_feature_*()` | Step through tracker/feature captures |
| `draw_path()` / `draw_tracker_paths()` / `draw_feature_paths()` | Global View path lines |
| **`SphereTrackers`** (`sphere_trackers.py`) | ~10 colored spheres on terrain grid vertices |
| `encode_id()` / `decode_id()` | Integer sphere ID ↔ RGB for color-buffer picking |
| `from_terrain()` | Places spheres on evenly spaced grid vertices |
| **`FeatureMap`** (`feature_map.py`) | Session landmark database for Part D |
| `register_view()` | Stores pose, keypoints, and descriptors at a reference viewpoint |
| `match_view()` | BFMatcher kNN + Lowe ratio → `{pt2d, pt3d}` correspondences |
| `save_to_json()` / `load_from_json()` | Persists landmark DB to `data/feature_maps/` |

### 4.3 `picking/`

| Symbol | Purpose |
|--------|---------|
| **`Picker`** (`picker.py`) | Correspondence list, FBO lifecycle, pose computation, overlays |
| `pick_2d()` / `pick_3d()` | Manual 2D click in Camera View, then 3D FBO pick on terrain |
| `auto_pick_spheres()` | Reads color buffer to find visible sphere IDs and 2D centroids |
| `compute_pose()` | Builds `K`, runs RANSAC + LM refinement, sets `computed_camera` |
| `snapshot()` / `restore()` | Per-pose pick state for playback picking |
| `create_detector()` (`feature_matcher.py`) | SIFT primary (`NORM_L2`), ORB fallback (`NORM_HAMMING`) |
| `detect_and_compute()` | Grayscale feature detection on a camera frame |
| `snap_to_nearest_keypoint()` | Maps a click to the nearest keypoint within 15 px |
| `filter_matches_knn()` | BFMatcher k=2 with Lowe ratio test (0.75) |

### 4.4 `ui/` and `utils/`

| Symbol | Purpose |
|--------|---------|
| **`Renderer`** (`renderer.py`) | Split-screen layout, orbit/drone Global camera, HUD |
| `render_global()` | Left viewport: terrain, paths, spheres, pick markers, camera glyphs |
| `render_camera_view()` | Right viewport: user 6-DOF view; optional diff overlay |
| `render_hud()` | Mode labels, key hints, status bar, drone-angle button |
| `grab_camera_view()` | Reads RGB pixels from Camera View for feature detection |
| `setup_lighting()` / `draw_ground_grid()` (`gl_helpers.py`) | Scene lighting and ground reference grid |
| `draw_text_2d()` / `text_width()` | GLUT bitmap font HUD text |
| `notify()` (`user_messages.py`) | Console log + timed on-screen toast |
| `generate()` (`generate_heightmap.py`) | Standalone multi-octave noise → RAW/PNG (development tool) |

---

## 5. Assignment Workflows (Parts A–D)

| Part | Requirement | Primary code path |
|------|-------------|-------------------|
| **A** | Record and play back a camera path | `Recorder.bookmark()`, `step_forward()`/`step_backward()`, `draw_path()` |
| **B** | Manual 2D–3D picking and pose estimation | `Picker.pick_2d()`/`pick_3d()`, `compute_pose()` |
| **C** | Automatic correspondences via colored spheres | `SphereTrackers`, `Picker.auto_pick_spheres()`, `_capture_tracker_frame()` |
| **D** | SIFT landmark map and runtime matching | `FeatureMap.register_view()`/`match_view()`, `feature_matcher`, `_capture_feature_frame()` |

**Shared constraints:** pose estimation requires **≥4** correspondences. After
computation, the Global View draws a green frustum (true camera) and an orange
frustum (estimated camera). Pressing **T** toggles a pixel-diff overlay in the Camera
View (3× amplified) between renders from both poses.

**Part A flow:** **R** starts recording; **B** bookmarks poses; **Ctrl+R** enters
playback; arrow keys step through bookmarks. The green path and yellow markers
appear in the Global View.

**Part B flow:** **P** snapshots the true camera; click 2D in Camera View then 3D on
terrain in Global View; **C** runs PnP.

**Part C flow:** **I** enters Trackers mode; **B** auto-picks visible spheres and
computes pose; **N**/**M** review captures.

**Part D flow:** **F** enters PRE; **V** registers a reference view; **P** maps
keypoints to 3D; **Enter** advances to RUN; **B** matches descriptors and computes
pose at new viewpoints.

---

## 6. Libraries and Algorithms

### Dependencies

| Library | Version (min) | Role |
|---------|---------------|------|
| **GLFW** | 2.6.0 | Window creation, keyboard/mouse/scroll callbacks |
| **PyOpenGL** | 3.1.6 | OpenGL 2.1 fixed-function rendering, FBO, `gluLookAt`, GLUT bitmap text |
| **PyOpenGL_accelerate** | 3.1.6 | Accelerated OpenGL bindings |
| **opencv-python** | 4.8.0 | Heightmap I/O, SIFT/ORB, BFMatcher, `solvePnPRansac`, `solvePnPRefineLM` |
| **numpy** | 1.24.0 | Mesh arrays, quaternion math, GPU buffer data |

No MediaPipe, deep-learning frameworks, or external SLAM libraries are used.

### Algorithms

| Component | Technique |
|-----------|-----------|
| Terrain mesh | Height-field triangulation stored in VBO/IBO buffers |
| 3D picking | Off-screen FBO with per-face unique RGB colors; `glReadPixels` → face index |
| Sphere picking | Per-sphere RGB ID encoding; full-frame color-buffer scan for visible IDs |
| Camera intrinsics | Pinhole model: `fx = fy = (h/2) / tan(fov/2)`, principal point at image center, zero distortion |
| Feature detection | OpenCV SIFT (primary) or ORB (fallback, 500 features) |
| Feature matching | `cv2.BFMatcher` kNN (k=2) with Lowe ratio test at 0.75 |
| Pose estimation | `solvePnPRansac` then `solvePnPRefineLM` on inliers; mean/max reprojection error logged |

For PnP math, coordinate conventions, and known limitations, see
[pose-estimation.md](pose-estimation.md).
