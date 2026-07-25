# Module reference

## `main.py`

- Initializes GLFW, requests OpenGL 2.1 context, creates 1400×700 window.
- Optional CLI: `python main.py <heightmap>` sets `HEIGHTMAP_PATH` for `Terrain`.
- Registers resize/key/mouse callbacks on `App`; runs update/render loop.

## `core/app_state.py`

- **composite_state** / **composite_state_from** — map runtime fields to nine flow-chart states (including `feature/pre_pick`).
- **can_transition** / **apply_transition** — validated keyboard transitions per `flow_chart.pdf`.
- **can_use_control** — per-state control matrix (state-only gate).
- **evaluate_control** — state matrix plus runtime preconditions (diff, captures, views).
- **ControlContext** — runtime snapshot passed to `evaluate_control()`.
- **TransitionAction** — `R`, `CTRL_R`, `P`, `I`, `F`, `ENTER`.
- **ControlAction** — movement, compute, diff, pose step, view step, mouse pick, etc.

## `core/app.py`

- **App** — wires `Terrain`, `Camera`, `Recorder`, `Picker`, `Renderer`,
  `SphereTrackers`, `FeatureMap`.
- **AppMode** — `NAVIGATE`, `PLAYBACK`, `PICK`.
- **FeaturePhase** — `OFF`, `PRE`, `RUN` (Part D; **F** / **Enter** per flow chart).
- Keyboard: mode switches routed through `core/app_state.py` (R, Ctrl+R, P, I, F, Enter),
  plus B, V, C, T, O, X, N, M, playback stepping, ESC quit — contextual keys gated via
  `_check_control()` → `evaluate_control()`.
- **\_capture_tracker_frame** — auto-pick + PnP when B pressed and recorder idle (Feature OFF).
- **\_capture_feature_frame** — descriptor match + PnP when B pressed in Feature RUN.
- **\_register_feature_view** — grab frame + detect features (**V** in PRE).

## `core/feature_map.py`

- **FeatureMap** — reference views, landmark DB, descriptor matching for Part D.
- **ReferenceView** / **Landmark** — stored keypoints, descriptors, 3D points.

## `core/camera.py`

- 6-DOF camera: position `vec3` + orientation unit quaternion `[x,y,z,w]`.
- Yaw/pitch via quaternion multiplication; forward motion constrained to XZ for W/S.
- `get_pose` / `set_pose` for recorder.
- `get_rotation_vector`, `get_translation_vector`, `set_from_rvec_tvec` bridge OpenCV.

## `core/terrain.py`

- **Terrain** — load heightmap, build mesh, GPU buffers.
- `draw` — shaded terrain for main views.
- `draw_for_picking` — per-face unique colors for FBO pass.
- `get_face_centroid(index)` — 3D point for a picked triangle.

## `core/sphere_trackers.py`

- **SphereTrackers** — fixed 3D sphere landmarks on terrain grid vertices.
- `encode_id` / `decode_id` — RGB color hack for FBO picking.
- `from_terrain` — placement; `draw` / `draw_for_picking` — GLU spheres.

## `core/recorder.py`

- **RecorderState** — `IDLE`, `RECORDING`, `PLAYBACK`.
- **Recorder** — navigation poses; tracker and feature true/computed pose lists;
  `bookmark`, `bookmark_tracker_pair`, `bookmark_feature_pair`,
  `step_tracker_*`, `step_feature_*`, `draw_path`, `draw_tracker_paths`,
  `draw_feature_paths`.

## `picking/feature_matcher.py`

- SIFT/ORB detector factory (SIFT primary), detect/compute, BF knnMatch + Lowe ratio,
  keypoint snap helper.

## `picking/picker.py`

- **Picker** — FBO lifecycle, manual pick, `auto_pick_spheres`, `compute_pose`,
  tracker pillars, `draw_camera_glyph` helpers.
- Stores `true_camera`, `computed_camera`, `rvec`, `tvec`.

## `ui/renderer.py`

- **Renderer** — viewport layout, global orbit camera (user zoom + auto-fit),
  optional drone-angle follow mode (HUD button), camera view rendering, HUD key
  groups, crosshair, diff overlay toggle, `grab_camera_view`, keypoint overlay.
- Constants: `FOV = 60`, `GLOBAL_FOV = 65`, orbit distance/azimuth/elevation.
  Global View: scroll zoom-to-cursor (orbit or drone dolly), Home reset (view + zoom),
  crosshair HUD button snaps drone-angle view; movement returns to orbit.

## `utils/gl_helpers.py`

- Lighting setup, ground grid, world axes, sky gradient.
- 2D ortho helpers, bitmap text via GLUT, HUD background/chip quads, `text_width`,
  circular HUD button + crosshair target icon helpers.

## `utils/generate_heightmap.py`

- Standalone script: multi-octave noise → 8-bit RAW + PNG preview.
- Not imported by the runtime app.
