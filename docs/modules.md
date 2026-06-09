# Module reference

## `main.py`

- Initializes GLFW, requests OpenGL 2.1 context, creates 1400×700 window.
- Optional CLI: `python main.py <heightmap>` sets `HEIGHTMAP_PATH` for `Terrain`.
- Registers resize/key/mouse callbacks on `App`; runs update/render loop.

## `core/app.py`

- **App** — wires `Terrain`, `Camera`, `Recorder`, `Picker`, `Renderer`,
  `SphereTrackers`.
- **AppMode** — `NAVIGATE`, `PLAYBACK`, `PICK`.
- Keyboard: mode switches (R, B, Ctrl+R, P, C, T, O, X, N, M), playback stepping,
  ESC quit.
- **\_capture_tracker_frame** — auto-pick + PnP when B pressed and recorder idle.
- **update** — continuous movement from held keys when allowed.
- **render** — builds HUD state dict and calls renderer methods.
- **\_do_pick** — maps GLFW cursor to GL coords and Camera View viewport bounds.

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
- **Recorder** — navigation poses; tracker true/computed pose lists;
  `bookmark`, `bookmark_tracker_pair`, `step_tracker_*`, `draw_path`,
  `draw_tracker_paths`.

## `picking/picker.py`

- **Picker** — FBO lifecycle, manual pick, `auto_pick_spheres`, `compute_pose`,
  tracker pillars, `draw_camera_glyph` helpers.
- Stores `true_camera`, `computed_camera`, `rvec`, `tvec`.

## `ui/renderer.py`

- **Renderer** — viewport layout, global orbit camera, camera view rendering,
  HUD, crosshair, diff overlay toggle.
- Constants: `FOV = 60`, orbit distance/azimuth/elevation.

## `utils/gl_helpers.py`

- Lighting setup, ground grid, world axes, sky gradient.
- 2D ortho helpers, bitmap text via GLUT, HUD background quads.

## `utils/generate_heightmap.py`

- Standalone script: multi-octave noise → 8-bit RAW + PNG preview.
- Not imported by the runtime app.
