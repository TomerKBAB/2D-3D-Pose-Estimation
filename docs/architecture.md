# Architecture

High-level structure of the application. For step-by-step flows, see:

- [code_flow_explanation.md](code_flow_explanation.md) — heightmap → mesh → render loop
- [picking_pose_flow.md](picking_pose_flow.md) — pick mode, FBO, solvePnP
- [trackers_mode.md](trackers_mode.md) — automatic sphere correspondences
- [feature_matching_mode.md](feature_matching_mode.md) — SIFT feature matching (Part D)

User controls and modes: [../README.md](../README.md).

## Overview

```mermaid
flowchart TB
  main[main.py] --> app[core/app.py]
  app --> terrain[core/terrain.py]
  app --> camera[core/camera.py]
  app --> recorder[core/recorder.py]
  app --> picker[picking/picker.py]
  app --> spheres[core/sphere_trackers.py]
  app --> renderer[ui/renderer.py]
  picker --> terrain
  picker --> camera
  renderer --> terrain
  renderer --> camera
  renderer --> picker
```

`main.py` creates the GLFW window (OpenGL 2.1 compatibility context), instantiates
`App`, and runs the poll/render loop. `App` owns all subsystems and routes input.

## Application modes

`App.mode` is one of `NAVIGATE`, `TRACKERS`, `PLAYBACK`, or `PICK` (`core/app.py`).

`Recorder.state` is separate: `IDLE`, `RECORDING`, or `PLAYBACK`. Recording overlays
Navigation (`App.mode` stays `NAVIGATE`). Playback is entered with **Ctrl+R** only while
recording; **R** from playback returns to Record, then **R** again returns to Navigation.

State transitions are enforced in `core/app_state.py` per `flow_chart.pdf`.

Per-state control matrix (keys, mouse, HUD) for all 9 chart states:
[state_controls.md](state_controls.md).

Movement via held keys (`_handle_held_keys`) runs in `NAVIGATE` and `TRACKERS`
(recording does not change `App.mode`).

## Trackers mode

Press **I** from Navigation to enter `TRACKERS`.
**B** runs automatic sphere picking from the Camera View color buffer, PnP, and
stores true/computed pose pairs. **N** / **M** step tracker timesteps. **I** exits
back to Navigation.

Details: [trackers_mode.md](trackers_mode.md).

## Feature matching mode (Part D)

**F** enters Feature PRE from Navigation; **Enter** advances to RUN. In PRE, **V** registers
reference views and **P** maps feature keypoints to 3D via picking. In RUN, idle **B** matches
descriptors against the landmark DB and runs PnP. Alternate lighting applies in RUN.

Details: [feature_matching_mode.md](feature_matching_mode.md).

## Render pipeline

Each frame (`App.render`):

1. `Renderer.render_global` — left half: scene-aware orbit overview (auto-frames
   terrain + paths) or live drone-angle follow (HUD button), tracker spheres,
   recorded paths, pick markers, camera glyphs.
2. `Renderer.render_camera_view` — right half: user 6-DOF camera, optional diff overlay.
3. `Renderer.render_hud` — full-window labels, status bar, key hints, drone-angle button.

Viewports use `glViewport` + `glScissor`. Each frame, Global View uses either:

- **Orbit mode (default):** distance and look-at computed from terrain bounds plus
  all recorded camera positions (`MIN_ORBIT_DISTANCE`, `GLOBAL_FOV`, azimuth/elevation
  in `ui/renderer.py`). Scroll zoom adjusts orbit distance; Home restores auto-fit.
- **Drone-angle mode:** Global View camera mirrors the true 6-DOF camera while it
  stays still (button snap). Any drone movement returns to fixed orbit immediately.
  Home clears drone mode, dolly offset, and orbit lock, then restores auto-fit zoom
  and framing.

## Terrain mesh

`Terrain` (`core/terrain.py`) loads or synthesizes a heightmap, builds a
triangulated grid with VBOs/IBO, and exposes `draw` (shaded) and `draw_for_picking`
(per-face unique RGB indices). See [heightmaps.md](heightmaps.md) for file formats.

## Color picking (FBO)

`Picker` uses an off-screen framebuffer — not legacy `GL_SELECT`:

**Manual pick (Global View):** render terrain with per-face colors; read cursor pixel.

**Trackers (Camera View):** render ID-colored spheres from user camera; read full
frame; decode IDs and compute 2D centroids.

Details: [picking_pose_flow.md](picking_pose_flow.md), [trackers_mode.md](trackers_mode.md).

## Pose estimation

On **C**, `Picker.compute_pose` builds intrinsics `K` from viewport + FOV (60°),
runs `cv2.solvePnPRansac` (fallback `solvePnP`), and sets `computed_camera`.
Entering pick mode (**P**) snapshots `true_camera` for comparison.

Details: [pose-estimation.md](pose-estimation.md).

## Diff overlay

With **T** enabled, `Renderer` compares pixel buffers from true vs estimated camera
renders, amplifies difference by 3×, and blends over the Camera View.

## OpenGL

Context is OpenGL 2.1 compatibility (fixed-function pipeline, `gluLookAt`, GLUT
bitmap fonts). FBO color picking uses extensions available in that profile.

## Module map

Per-file responsibilities: [modules.md](modules.md).
