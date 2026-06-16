"""
2D feature matching for Mode D (ORB + Brute-Force + PnP RANSAC).

Pre phase: accumulate ORB descriptors with 3D world points from picking.
Run phase: match live features against the reference database and estimate pose.
"""

from __future__ import annotations

from collections.abc import Callable

import cv2  # type: ignore
import numpy as np

from core.camera import Camera


class FeatureMatcher:
    """ORB reference database and live pose estimation via feature matching."""

    MAX_FEATURES_PER_VIEW = 200
    MATCH_RATIO = 0.75

    def __init__(self, fov_deg: float = 60.0):
        self.fov_deg = fov_deg
        self.orb = cv2.ORB_create(nfeatures=self.MAX_FEATURES_PER_VIEW)
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

        self.ref_descriptors: np.ndarray | None = None
        self.ref_pts3d: list[np.ndarray] = []
        self.ref_pts2d: list[np.ndarray] = []
        self.ref_views: list[dict] = []

        self.last_matches: list[dict] = []

    @property
    def num_reference_features(self) -> int:
        return len(self.ref_pts3d)

    @property
    def num_reference_views(self) -> int:
        return len(self.ref_views)

    def clear(self):
        self.ref_descriptors = None
        self.ref_pts3d.clear()
        self.ref_pts2d.clear()
        self.ref_views.clear()
        self.last_matches.clear()

    @staticmethod
    def _to_gray(image: np.ndarray) -> np.ndarray:
        if image.ndim == 2:
            return image
        if image.shape[2] == 4:
            image = image[:, :, :3]
        return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

    def detect_keypoints(self, image: np.ndarray) -> tuple[list, np.ndarray | None]:
        gray = self._to_gray(image)
        keypoints, descriptors = self.orb.detectAndCompute(gray, None)
        return keypoints or [], descriptors

    def add_reference_view(self, image: np.ndarray, pose: dict,
                           correspondences: list[dict]) -> int:
        """
        Append ORB features from one setup view.

        Each correspondence is {pt2d, pt3d, descriptor_row_index}.
        Returns the number of features added.
        """
        if not correspondences:
            return 0

        _, descriptors = self.detect_keypoints(image)
        if descriptors is None:
            return 0

        added = 0
        new_desc_rows: list[np.ndarray] = []
        for corr in correspondences:
            idx = corr["desc_index"]
            if idx < 0 or idx >= len(descriptors):
                continue
            new_desc_rows.append(descriptors[idx])
            self.ref_pts3d.append(corr["pt3d"].copy())
            self.ref_pts2d.append(corr["pt2d"].copy())
            added += 1

        if not new_desc_rows:
            return 0

        block = np.vstack(new_desc_rows).astype(np.uint8)
        if self.ref_descriptors is None:
            self.ref_descriptors = block
        else:
            self.ref_descriptors = np.vstack([self.ref_descriptors, block])

        self.ref_views.append({
            "pose": {
                "position": pose["position"].copy(),
                "orientation": pose["orientation"].copy(),
            },
            "num_features": added,
        })
        return added

    def _build_intrinsics(self, viewport_w: int, viewport_h: int) -> np.ndarray:
        fx = fy = (viewport_h / 2.0) / np.tan(np.radians(self.fov_deg / 2.0))
        cx = viewport_w / 2.0
        cy = viewport_h / 2.0
        return np.array([[fx, 0, cx],
                         [0, fy, cy],
                         [0,  0,  1]], dtype=np.float64)

    def estimate_pose(self, image: np.ndarray,
                      viewport_w: int, viewport_h: int) -> tuple[Camera | None, list[dict], np.ndarray | None, np.ndarray | None]:
        """
        Match live ORB features to the reference DB, filter with RANSAC PnP.

        Returns (estimated_camera, inlier_matches) where each match is
        {pt2d, pt3d, ref_pt2d}.
        """
        self.last_matches.clear()

        if self.ref_descriptors is None or len(self.ref_pts3d) < 4:
            print(f"[FeatureMatcher] Need reference features (have {len(self.ref_pts3d)}).")
            return None, [], None, None

        keypoints, live_desc = self.detect_keypoints(image)
        if live_desc is None or len(keypoints) < 4:
            print("[FeatureMatcher] Too few live features detected.")
            return None, [], None, None

        # Match descriptors. With crossCheck=True, this automatically filters ambiguous matches.
        matches = self.bf.match(live_desc, self.ref_descriptors)
        
        # Sort by distance and keep the best ones (optional but helps RANSAC speed)
        matches = sorted(matches, key=lambda x: x.distance)
        good = matches[:100]  # keep top 100 matches

        if len(good) < 4:
            print(f"[FeatureMatcher] Too few matches ({len(good)}).")
            return None, [], None, None

        pts3d = np.array([self.ref_pts3d[m.trainIdx] for m in good], dtype=np.float64)
        pts2d = np.array([
            keypoints[m.queryIdx].pt for m in good
        ], dtype=np.float64)

        K = self._build_intrinsics(viewport_w, viewport_h)
        dist = np.zeros((4, 1), dtype=np.float64)
        obj_pts = pts3d.reshape(-1, 1, 3)
        img_pts = pts2d.reshape(-1, 1, 2)

        success, rvec, tvec, inliers = cv2.solvePnPRansac(
            obj_pts, img_pts, K, dist,
            iterationsCount=200,
            reprojectionError=8.0,
            confidence=0.99,
        )

        if not success or inliers is None or len(inliers) < 4:
            print("[FeatureMatcher] solvePnPRansac failed.")
            return None, [], None, None

        inlier_idx = inliers.flatten()
        inlier_matches: list[dict] = []
        for i in inlier_idx:
            m = good[int(i)]
            inlier_matches.append({
                "pt2d": np.array(keypoints[m.queryIdx].pt, dtype=np.float64),
                "pt3d": self.ref_pts3d[m.trainIdx].copy(),
                "ref_pt2d": self.ref_pts2d[m.trainIdx].copy(),
            })

        cam = Camera()
        cam.set_from_rvec_tvec(rvec, tvec)
        self.last_matches = inlier_matches

        proj, _ = cv2.projectPoints(
            np.array([m["pt3d"] for m in inlier_matches], dtype=np.float64).reshape(-1, 1, 3),
            rvec, tvec, K, dist)
        errs = np.linalg.norm(
            proj.reshape(-1, 2) - np.array([m["pt2d"] for m in inlier_matches]),
            axis=1)
        print(f"[FeatureMatcher] Pose estimated with {len(inlier_matches)} inliers. "
              f"Mean reproj error: {errs.mean():.2f} px")
        return cam, inlier_matches, rvec, tvec
