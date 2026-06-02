# Architecture

High-level structure of the application. For step-by-step flows, see:

- [code_flow_explanation.md](code_flow_explanation.md) — heightmap → mesh → render loop
- [picking_pose_flow.md](picking_pose_flow.md) — pick mode, FBO, solvePnP

User controls and modes: [../README.md](../README.md).

## Overview

```mermaid
flowchart TB
  main[main.py] --> app[core/app.py]
  app --> terrain[core/terrain.py]
  app --> camera[core/camera.py]
  app --> recorder[core/recorder.py]
  app --> picker[picking/picker.py]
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

`App.mode` is one of `NAVIGATE`, `PLAYBACK`, or `PICK` (`core/app.py`).

`Recorder.state` is separate: `IDLE`, `RECORDING`, or `PLAYBACK`. You can record
while navigating; playback sets `App.mode` to `PLAYBACK` and loads bookmarked poses
into the user camera.

Movement via held keys (`_handle_held_keys`) runs only in `NAVIGATE` (recording
does not change `App.mode`).

## Render pipeline

Each frame (`App.render`):

1. `Renderer.render_global` — left half: fixed-orbit overview, terrain, recorded
   path, pick markers, true/estimated camera glyphs.
2. `Renderer.render_camera_view` — right half: user 6-DOF camera, optional diff overlay.
3. `Renderer.render_hud` — full-window labels, status bar, key hints.

Viewports use `glViewport` + `glScissor`. Global orbit parameters live in
`ui/renderer.py` (`ORBIT_DISTANCE`, azimuth, elevation).

## Terrain mesh

`Terrain` (`core/terrain.py`) loads or synthesizes a heightmap, builds a
triangulated grid with VBOs/IBO, and exposes `draw` (shaded) and `draw_for_picking`
(per-face unique RGB indices). See [heightmaps.md](heightmaps.md) for file formats.

## Color picking (FBO)

`Picker` uses an off-screen framebuffer at Camera View resolution — not legacy
`GL_SELECT`:

1. Render terrain with per-face colors into the FBO.
2. `glReadPixels` at the cursor (GL Y from bottom; app converts from GLFW).
3. Decode RGB → face index → triangle centroid as 3D world point.
4. Store 2D–3D correspondence and draw tracker pillars.

Details: [picking_pose_flow.md](picking_pose_flow.md).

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
