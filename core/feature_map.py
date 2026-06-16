"""
3D landmark database for Feature Matching Mode (Part D).

Reference views store detected keypoints/descriptors at registration time.
Landmarks link a descriptor row to a world-space 3D point from manual picking.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import cv2  # type: ignore
import numpy as np

from picking import feature_matcher


@dataclass
class ReferenceView:
    """One registered camera viewpoint with detected features."""
    view_index: int
    pose: dict
    keypoints: list = field(default_factory=list)
    descriptors: np.ndarray = field(
        default_factory=lambda: np.zeros((0, 32), dtype=np.uint8))


@dataclass
class Landmark:
    """A mapped 3D point with its ORB/SIFT descriptor."""
    landmark_id: int
    descriptor: np.ndarray
    pt3d: np.ndarray
    ref_view_index: int
    kp_pt2d: np.ndarray


class FeatureMap:
    """Session landmark database built during Feature PRE phase."""

    def __init__(self):
        self.reference_views: list[ReferenceView] = []
        self.landmarks: list[Landmark] = []
        self._next_landmark_id = 0
        self._active_view_index: int = -1
        self.detector = None
        self.norm_type: int | None = None
        self.detector_name: str = ""

        # Pending snap state for landmark registration (Pre + Pick)
        self.pending_kp_index: int | None = None
        self.pending_descriptor: np.ndarray | None = None

        self._init_detector()

    def _init_detector(self, prefer_sift: bool = False):
        self.detector, self.norm_type = feature_matcher.create_detector(
            prefer_sift=prefer_sift)
        self.detector_name = (
            "SIFT" if self.norm_type == cv2.NORM_L2 else "ORB")

    def clear(self):
        self.reference_views.clear()
        self.landmarks.clear()
        self._next_landmark_id = 0
        self._active_view_index = -1
        self.clear_pending()

    def clear_pending(self):
        self.pending_kp_index = None
        self.pending_descriptor = None

    @property
    def active_view(self) -> ReferenceView | None:
        if self._active_view_index < 0:
            return None
        if self._active_view_index >= len(self.reference_views):
            return None
        return self.reference_views[self._active_view_index]

    @property
    def landmark_count(self) -> int:
        return len(self.landmarks)

    @property
    def view_count(self) -> int:
        return len(self.reference_views)

    def register_view(self, pose: dict, image_rgb: np.ndarray) -> ReferenceView:
        """Detect features at the current pose and append a reference view."""
        kps, desc = feature_matcher.detect_and_compute(self.detector, image_rgb)
        view = ReferenceView(
            view_index=len(self.reference_views),
            pose=pose,
            keypoints=kps,
            descriptors=desc,
        )
        self.reference_views.append(view)
        self._active_view_index = view.view_index
        print(f"[FeatureMap] View {view.view_index + 1} registered: "
              f"{len(kps)} keypoint(s) ({self.detector_name}).")
        return view

    def set_pending_keypoint(self, kp_index: int) -> bool:
        """Store descriptor for a snapped keypoint on the active reference view."""
        view = self.active_view
        if view is None:
            print("[FeatureMap] Register a view with V first.")
            return False
        if kp_index < 0 or kp_index >= len(view.keypoints):
            print("[FeatureMap] Invalid keypoint index.")
            return False
        if view.descriptors.size == 0:
            print("[FeatureMap] No descriptors on active view.")
            return False

        self.pending_kp_index = kp_index
        self.pending_descriptor = view.descriptors[kp_index].copy()
        kp = view.keypoints[kp_index]
        print(f"[FeatureMap] Keypoint ({kp.pt[0]:.0f}, {kp.pt[1]:.0f}) "
              f"ready — click terrain in Global View.")
        return True

    def add_landmark(self, pt3d: np.ndarray) -> Landmark | None:
        """Complete landmark registration using pending descriptor + 3D point."""
        if self.pending_descriptor is None or self.pending_kp_index is None:
            print("[FeatureMap] Snap to a keypoint in Camera View first.")
            return None

        view = self.active_view
        if view is None:
            return None

        kp = view.keypoints[self.pending_kp_index]
        lm = Landmark(
            landmark_id=self._next_landmark_id,
            descriptor=self.pending_descriptor.copy(),
            pt3d=pt3d.copy(),
            ref_view_index=view.view_index,
            kp_pt2d=np.array([kp.pt[0], kp.pt[1]], dtype=np.float64),
        )
        self.landmarks.append(lm)
        self._next_landmark_id += 1
        self.clear_pending()
        print(f"[FeatureMap] Landmark #{lm.landmark_id} at {pt3d.round(3)} "
              f"(total {len(self.landmarks)}).")
        return lm

    def _train_matrix(self) -> np.ndarray:
        if not self.landmarks:
            return np.zeros((0, 32), dtype=np.uint8)
        return np.vstack([lm.descriptor for lm in self.landmarks])

    def match_view(
        self,
        query_keypoints,
        query_descriptors: np.ndarray,
        *,
        ratio: float = feature_matcher.RATIO_TEST,
    ) -> list[dict]:
        """
        Match query descriptors against stored landmarks.
        Returns list of {pt2d, pt3d} correspondences (OpenCV image coords).
        """
        if len(self.landmarks) < 4:
            print(f"[FeatureMap] Need ≥4 landmarks, have {len(self.landmarks)}.")
            return []

        if query_descriptors.size == 0:
            print("[FeatureMap] No features detected in current view.")
            return []

        train = self._train_matrix()
        matches = feature_matcher.match_descriptors(
            query_descriptors, train, self.norm_type, ratio=ratio)

        # One correspondence per landmark (best query match wins)
        best_by_landmark: dict[int, tuple] = {}
        for m in matches:
            lm_idx = m.trainIdx
            if lm_idx not in best_by_landmark or m.distance < best_by_landmark[lm_idx][0]:
                best_by_landmark[lm_idx] = (m.distance, m.queryIdx)

        correspondences: list[dict] = []
        used_query: set[int] = set()
        for lm_idx, (_, q_idx) in sorted(best_by_landmark.items(),
                                         key=lambda x: x[1][0]):
            if q_idx in used_query:
                continue
            used_query.add(q_idx)
            kp = query_keypoints[q_idx]
            lm = self.landmarks[lm_idx]
            correspondences.append({
                "pt2d": np.array([kp.pt[0], kp.pt[1]], dtype=np.float64),
                "pt3d": lm.pt3d.copy(),
            })

        print(f"[FeatureMap] {len(correspondences)} match(es) from "
              f"{len(query_keypoints)} keypoint(s) ({self.detector_name}).")
        return correspondences
