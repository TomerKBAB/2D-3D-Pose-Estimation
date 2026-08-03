# Feature Matching Mode (Part D)

Automatic 2D–3D correspondences via SIFT feature detection and descriptor matching
(ORB fallback when SIFT is unavailable).
Part D of the mini-project spec.

## Overview

**F** enters Feature PRE from Navigation; **Enter** advances PRE → RUN (requires ≥4 landmarks); **F** exits PRE or RUN back to Navigation.

| Phase | HUD | Lighting |
| ----- | --- | -------- |
| PRE | `FEATURE: PRE` | Default |
| RUN | `FEATURE: RUN` | Alternate (lighting experiment) |

When Feature Mode is ON, idle **B** runs feature capture instead of tracker capture (Part C).

## Pre phase — build landmark map

1. Press **F** to enter PRE.
2. Fly to a reference viewpoint → **V** registers the view (SIFT detect + compute).
3. Press **P** → for each landmark: click near a keypoint in **Camera View** (snaps to nearest keypoint), then click terrain in **Global View**.
4. Repeat **V** at additional viewpoints; register landmarks from diverse views.
5. Press **N** / **M** to step between saved reference views — the camera snaps to each view's pose and saved picks reappear (green crosses, red pillars). Feature keypoints are recomputed in memory but cyan dots are shown only while pick mode (**P**) is on. If no views exist yet, a message appears in the terminal and as a center-screen popup (3–8 seconds based on text length). Status bar shows `View: k/N`.
6. Press **Enter** to enter RUN (requires ≥4 landmarks). Press **F** to exit PRE back to Navigation.

Progress is auto-saved per heightmap (see [Persistence](#persistence) below). Press **V** or **N**/**M** at a saved viewpoint to reactivate it and restore pick overlays; press **P** to show keypoint dots for landmark picking.

## Persistence

PRE-phase landmark data is stored in JSON, one file per heightmap:

| Heightmap | JSON path |
| --------- | --------- |
| `maps/foo.png` | `data/feature_maps/foo.json` |
| Synthetic (no CLI path) | `data/feature_maps/synthetic.json` |

### Auto-save / auto-load

- **Enter PRE** (**F** from OFF): loads existing data for the current map if present.
- **Register view** (**V**) or **complete a landmark pick**: saves immediately (views without picks are skipped — see below).
- **Leave PRE** (**F** to OFF or **Enter** to RUN): final save.

**Only views with at least one completed 2D–3D landmark are written to JSON.** A view registered with **V** that you never picked on stays available for the rest of the session (**N**/**M** still step to it), but is dropped on save — its keypoints are recomputed on revisit anyway, so an empty entry would only store a pose. Surviving views are renumbered on save so `view_index` stays contiguous.

Each saved reference view contains the camera pose and all 2D–3D picks (including per-landmark descriptors for RUN matching). View-level feature keypoints are not stored — **V** or **N**/**M** re-runs detection when you visit a saved viewpoint; cyan dots are drawn only in pick mode (**P**). JSON includes `detector_name` (`SIFT` or `ORB`).

### Resuming work

1. Enter PRE — prior views and landmarks are restored from JSON.
2. Press **N** / **M** to browse saved reference views, or fly to a saved viewpoint and press **V** — green crosses and red pillars appear from saved picks. Press **P** to show cyan keypoint dots for snapping.
3. WASD movement hides on-screen overlays temporarily; data remains in JSON. Press **V** or **N**/**M** to restore overlays.
4. Snapping to an already-mapped keypoint is rejected (terminal + popup warning).

Older v1 JSON files with embedded view keypoints/descriptors still load; ignored keypoints/descriptors are dropped on the next save.

**Detector mismatch:** If `detector_name` in the JSON does not match the current detector (e.g. map saved with ORB, app now uses SIFT), load is refused with a terminal and popup message — descriptors are incompatible; register views and landmarks again, then re-save.

Delete the JSON file to reset progress for that map.

## Run phase — match and estimate pose

1. Fly to a new viewpoint → **B** captures true pose, matches features, runs PnP.
2. True position, computed position, and position error are printed to the terminal and shown in a center-screen popup (3–8 seconds based on text length). No 2D pick overlays are shown in RUN (PRE landmarks were mapped at other viewpoints).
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

  App->>App: grab_camera_view + detect features (SIFT)
  App->>FM: match_view(descriptors)
  FM-->>App: 2D-3D correspondences
  App->>Picker: set picks + compute_pose
  App->>Recorder: bookmark_feature_pair
```

## Detector / matcher stack

- **SIFT** + **BFMatcher** (knnMatch, Lowe ratio 0.75) + **solvePnPRansac**
- **ORB** fallback if SIFT creation fails (`cv2.ORB_create`, Hamming norm)

## Related docs

- [trackers_mode.md](trackers_mode.md) — Part C (sphere color picking)
- [picking_pose_flow.md](picking_pose_flow.md) — manual pick mode (Part B)
- [pose-estimation.md](pose-estimation.md) — solvePnP details
