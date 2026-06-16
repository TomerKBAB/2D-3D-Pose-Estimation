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
5. Press **F** again (or **Enter**) to enter RUN (requires ≥4 landmarks).

## Run phase — match and estimate pose

1. Fly to a new viewpoint → **B** captures true pose, matches features, runs PnP.
2. **N** / **M** step feature captures; **T** diff overlay; Global View shows true vs computed paths.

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
