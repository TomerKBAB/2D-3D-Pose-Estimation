"""
Report how well each saved landmark agrees with its own reference view.

Projects every landmark's 3D point through the view pose it was picked from and
measures the distance to the stored 2D keypoint.  Read-only.

Usage:  python -m utils.check_feature_map [data/feature_maps/map1.json]
"""

import json
import sys

import numpy as np

from core.camera import Camera
from ui.renderer import Renderer

LARGE_ERROR_FRACTION = 0.03     # of the viewport height


def landmark_errors(view: dict) -> np.ndarray:
    """Pixel error of every landmark in one saved reference view."""
    cam = Camera()
    cam.set_pose({k: np.array(v, dtype=np.float64)
                  for k, v in view["pose"].items()})
    rot = cam.rotation_matrix[:3, :3]
    w, h = view["viewport_w"], view["viewport_h"]
    f = (h / 2.0) / np.tan(np.radians(Renderer.FOV / 2.0))
    errors = []
    for pick in view["picks"]:
        x, y, z = rot.T @ (np.array(pick["pt3d"]) - cam.position)
        proj = np.array([w / 2.0 + f * x / -z, h / 2.0 - f * y / -z])
        errors.append(np.linalg.norm(proj - pick["kp_pt2d"]))
    return np.array(errors)


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "data/feature_maps/map1.json"
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    for view in data["reference_views"]:
        err = landmark_errors(view)
        limit = LARGE_ERROR_FRACTION * view["viewport_h"]
        print(f"view {view['view_index'] + 1}: {len(err)} landmarks, "
              f"median {np.median(err):.1f} px, 90th pct "
              f"{np.percentile(err, 90):.1f} px, max {err.max():.1f} px, "
              f"{int((err > limit).sum())} over {limit:.0f} px")


if __name__ == "__main__":
    main()
