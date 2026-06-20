# Feature Matching Mode (Part D)

Automatic 2D–3D correspondences via ORB feature detection and descriptor matching.
Part D of the mini-project spec.

## Overview

**F** cycles Feature Mode: OFF → PRE → RUN → OFF.

| Phase | HUD | Lighting |
| ----- | --- | -------- |
| PRE | `FEATURE: PRE` | Default |
| RUN | `FEATURE: RUN` | Alternate (lighting experiment) |

When Feature Mode is ON, idle **B** runs feature capture instead of tracker capture (Part C).

## Pre phase — build landmark map

1. Press **F** to enter PRE.
2. Fly to a reference viewpoint → **V** registers the view (ORB detect + compute).
3. Press **P** → for each landmark: click near a keypoint in **Camera View** (snaps to nearest ORB point), then click terrain in **Global View**.
4. Repeat **V** at additional viewpoints; register landmarks from diverse views.
5. Press **N** / **M** to step between saved reference views — the camera snaps to each view's pose, saved picks reappear (green crosses, red pillars), and ORB keypoints are recomputed (cyan dots). If no views exist yet, the terminal prints a message. Status bar shows `View: k/N`.
6. Press **F** again (or **Enter**) to enter RUN (requires ≥4 landmarks).

Progress is auto-saved per heightmap (see [Persistence](#persistence) below). Press **V** or **N**/**M** at a saved viewpoint to reactivate it and recompute ORB overlays.

## Persistence

PRE-phase landmark data is stored in JSON, one file per heightmap:

| Heightmap | JSON path |
| --------- | --------- |
| `maps/foo.png` | `data/feature_maps/foo.json` |
| Synthetic (no CLI path) | `data/feature_maps/synthetic.json` |

### Auto-save / auto-load

- **Enter PRE** (**F** from OFF): loads existing data for the current map if present.
- **Register view** (**V**) or **complete a landmark pick**: saves immediately.
- **Leave PRE** (**F** to OFF or **Enter** to RUN): final save.

Each saved reference view contains the camera pose and all 2D–3D picks (including per-landmark descriptors for RUN matching). View-level ORB keypoints (cyan dots) are not stored — **V** re-runs detection when you visit a saved viewpoint.

### Resuming work

1. Enter PRE — prior views and landmarks are restored from JSON.
2. Press **N** / **M** to browse saved reference views, or fly to a saved viewpoint and press **V** — green crosses and red pillars appear from saved picks; cyan ORB dots appear after ORB is recomputed.
3. WASD movement hides on-screen overlays temporarily; data remains in JSON. Press **V** or **N**/**M** to restore overlays.
4. Snapping to an already-mapped keypoint is rejected (console warning).

Older v1 JSON files with embedded view ORBs still load; ignored keypoints/descriptors are dropped on the next save.

Delete the JSON file to reset progress for that map. ORB and SIFT descriptors are not interchangeable — rebuild the map if the detector changes.

## Run phase — match and estimate pose

1. Fly to a new viewpoint → **B** captures true pose, matches features, runs PnP.
2. The terminal prints true position, computed position, and position error. No 2D pick overlays are shown in RUN (PRE landmarks were mapped at other viewpoints).
3. **Global View** shows true (green) vs computed (orange) camera paths and frustums for all captures.
4. Move to another viewpoint and press **B** again to add another timestamp.
5. **N** / **M** step between saved **B** captures — the camera snaps to that capture's true pose in both Global and Camera views. (In PRE, **N**/**M** step reference views instead; see [Pre phase](#pre-phase--build-landmark-map).)
6. **T** diff overlay works at a capture pose (or after stepping with **N**/**M**). Movement returns to live navigation.

## Capture flow (B while RUN)

```mermaid
sequenceDiagram
  participant App
  participant FM as FeatureMap
  participant Picker
  participant Recorder

  App->>App: grab_camera_view + detect ORB
  App->>FM: match_view(descriptors)
  FM-->>App: 2D-3D correspondences
  App->>Picker: set picks + compute_pose
  App->>Recorder: bookmark_feature_pair
```

## Detector / matcher stack

- **ORB** + **BFMatcher** (knnMatch, Lowe ratio 0.75) + **solvePnPRansac**
- **SIFT** fallback if ORB creation fails or fewer than 4 matches after ORB

## Related docs

- [trackers_mode.md](trackers_mode.md) — Part C (sphere color picking)
- [picking_pose_flow.md](picking_pose_flow.md) — manual pick mode (Part B)
- [pose-estimation.md](pose-estimation.md) — solvePnP details
