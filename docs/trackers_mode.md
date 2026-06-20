# Trackers mode

Automatic 2D–3D correspondences using pre-placed colored spheres and color-buffer
picking. Part C of the mini-project spec.

## Overview

At startup, `SphereTrackers.from_terrain()` places ~10 spheres on a regular grid
of terrain mesh vertices. Each sphere has:

- A **world-space center** (3D landmark for PnP).
- A **unique ID color** for FBO picking (`encode_id` / `decode_id` in
  [core/sphere_trackers.py](../core/sphere_trackers.py)).

Press **I** from Navigate mode (recorder idle, Feature Mode off) to toggle
Trackers mode on and off. While in Trackers mode, **B** runs automatic sphere
picking from the Camera View color buffer, PnP, and stores true/computed pose
pairs. **N** / **M** step tracker timesteps.

| Recorder state | **B** action (in Trackers mode) |
| -------------- | ------------------------------- |
| **IDLE** | Tracker capture: true pose + auto-pick + PnP + computed pose |
| **RECORDING** | Navigation bookmark (Part A) — entering recording exits Trackers |
| **PLAYBACK** | Ignored |

## Capture flow (B in Trackers mode)

```mermaid
sequenceDiagram
  participant App
  participant Picker
  participant Recorder

  App->>Picker: auto_pick_spheres (FBO from user camera)
  Picker->>Picker: decode IDs, 2D centroids per sphere
  App->>Picker: compute_pose (≥4 pairs)
  App->>Recorder: bookmark_tracker_pair(true, computed, snapshot)
```

1. Render terrain into the FBO **depth buffer only** (occlusion pass).
2. Render ID-colored spheres with depth testing so hidden spheres are rejected.
3. Read the color buffer; group pixels by decoded sphere ID.
4. Compute each sphere's 2D centroid (OpenCV image coordinates).
5. Pair centroids with known 3D centers from `sphere_trackers.positions[id]`.
6. Run `cv2.solvePnPRansac` (fallback `solvePnP`).
7. Append parallel entries to `tracker_true_poses` and `tracker_computed_poses`.

If fewer than 4 **unoccluded** spheres are visible, nothing is stored.

## Capture markers (Camera View)

After a successful **B** capture, green plus markers appear at each auto-picked
2D point. They are cleared as soon as you move the camera (WASD, arrows, etc.).
Press **N** / **M** to step a saved capture — markers reappear for that step.

## Stepping and diff

- **N** / **M** — step forward/back through tracker captures (recorder not in
  playback). Loads the true pose into the live camera and restores the picker
  snapshot (picks, true/computed cameras, PnP results) for that step.
- **T** — diff overlay comparing true vs computed renders in Camera View.

## Global View

While Trackers mode is active, `Recorder.draw_tracker_paths()` draws a
PDF-style fly-through (hidden when you exit Trackers mode; data is kept in memory
and redrawn when you re-enter):

- Green / orange polylines — true and computed camera paths.
- Small waypoint spheres at each capture.
- Camera frustum glyphs at every true and computed pose (thicker at the current
  **N** / **M** step).
- Legend labels: **TRUE path / camera** and **COMPUTED path / camera**.

The live green frustum follows your current camera; orange shows the latest
computed estimate.

Navigation path from Part A (`draw_path`) is drawn separately when bookmarks exist.

## Color ID encoding

Per [trackers-mode.mdc](../.cursor/rules/trackers-mode.mdc):

```python
r = (i & 0x000000FF)
g = (i & 0x0000FF00) >> 8
b = (i & 0x00FF0000) >> 16
pickedID = data[0] + data[1]*256 + data[2]*256*256
```

Display rendering uses HSV hues for readability; picking pass uses exact ID colors.

## Related docs

- [picking_pose_flow.md](picking_pose_flow.md) — manual pick mode (Part B)
- [pose-estimation.md](pose-estimation.md) — solvePnP details
- [architecture.md](architecture.md) — system overview
