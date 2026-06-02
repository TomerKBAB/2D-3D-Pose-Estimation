# Pose estimation

## Problem

Given known 3D points on the terrain (from picking) and their 2D projections in the
Camera View, estimate the camera pose (rotation + translation) that explains the
correspondences.

This is the Perspective-n-Point (PnP) problem, solved here with OpenCV.

## Correspondences

Each pick stores:

- **pt3d** — centroid of the picked triangle in world space (Y-up, right-handed).
- **pt2d** — click position in Camera View pixel coordinates, converted to
  OpenCV image space (origin top-left, Y increasing downward).

The 3D point is a **face centroid**, not the exact ray–surface hit, which adds small
error on steep slopes.

## Intrinsics

`Picker` builds camera matrix `K` from the Camera View size and `Renderer.FOV` (60°):

```
fx = fy = (viewport_h / 2) / tan(fov/2)
cx = viewport_w / 2
cy = viewport_h / 2
```

Distortion coefficients are zero (4×1 vector).

## Solver

`compute_pose` in `picking/picker.py`:

1. **Primary:** `cv2.solvePnPRansac` — 200 iterations, reprojection error 8 px,
   confidence 0.99.
2. **Fallback:** `cv2.solvePnP` with `SOLVEPNP_ITERATIVE` if RANSAC fails.

On success, `Camera.set_from_rvec_tvec` builds the estimated camera for rendering.
Console output includes mean and max reprojection error in pixels.

## True vs estimated camera

When pick mode starts (**P**), the current user camera is copied to `true_camera`.
After **C**, `computed_camera` holds the PnP result.

- Global View: green frustum = true, orange = estimated.
- Camera View with **T**: amplified pixel difference between renders from both poses.

## Coordinate conventions

| System | Handedness | Up | Notes |
|--------|------------|-----|-------|
| World / GL scene | Right-handed | +Y | Terrain on XZ plane |
| OpenCV image | — | Y down | Used for `pts2d` and `K` |
| GLFW cursor | — | Y down from top | Converted to GL bottom-left for `glReadPixels` |

## Limitations

- Needs **≥4** non-degenerate correspondences; more picks usually help.
- Planar or nearly planar point sets can be ambiguous (depth / scale).
- Centroid picking biases points toward triangle centers.
- No lens distortion modeled.
- Educational demo — not tuned for real-world SLAM or noisy detections.
