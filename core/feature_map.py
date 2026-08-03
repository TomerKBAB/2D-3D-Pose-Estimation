"""
3D landmark database for Feature Matching Mode (Part D).

Reference views hold in-memory SIFT/ORB keypoints/descriptors (recomputed with V).
Landmarks link a descriptor row to a world-space 3D point from manual picking.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
import tempfile
import cv2  # type: ignore
import numpy as np

from picking import feature_matcher
from utils.user_messages import notify

_SCHEMA_VERSION = 2
_SUPPORTED_SCHEMA_VERSIONS = (1, 2)


@dataclass
class Landmark:
    """A mapped 3D point with its ORB/SIFT descriptor."""
    landmark_id: int
    descriptor: np.ndarray
    pt3d: np.ndarray
    ref_view_index: int
    kp_pt2d: np.ndarray
    kp_index: int = -1
    kp_uv: np.ndarray | None = None


@dataclass
class ReferenceView:
    """One registered camera viewpoint with detected features."""
    view_index: int
    pose: dict
    keypoints: list = field(default_factory=list)
    descriptors: np.ndarray = field(
        default_factory=lambda: np.zeros((0, 32), dtype=np.uint8))
    picks: list[Landmark] = field(default_factory=list)
    viewport_w: int = 0
    viewport_h: int = 0


def _pose_to_dict(pose: dict) -> dict:
    return {
        "position": pose["position"].tolist(),
        "orientation": pose["orientation"].tolist(),
    }


def _pose_from_dict(data: dict) -> dict:
    return {
        "position": np.array(data["position"], dtype=np.float64),
        "orientation": np.array(data["orientation"], dtype=np.float64),
    }


def _landmark_to_dict(lm: Landmark) -> dict:
    out = {
        "landmark_id": lm.landmark_id,
        "descriptor": lm.descriptor.tolist(),
        "pt3d": lm.pt3d.tolist(),
        "kp_pt2d": lm.kp_pt2d.tolist(),
        "kp_index": lm.kp_index,
    }
    if lm.kp_uv is not None:
        out["kp_uv"] = lm.kp_uv.tolist()
    return out


def _descriptor_dtype_for_detector(detector_name: str) -> type:
    """SIFT descriptors are float32; ORB descriptors are uint8."""
    if detector_name == "SIFT":
        return np.float32
    return np.uint8


def _landmark_from_dict(
    data: dict, ref_view_index: int, *, detector_name: str = "",
) -> Landmark:
    desc_dtype = _descriptor_dtype_for_detector(detector_name)
    kp_uv = None
    if "kp_uv" in data:
        kp_uv = np.array(data["kp_uv"], dtype=np.float64)
    return Landmark(
        landmark_id=int(data["landmark_id"]),
        descriptor=np.array(data["descriptor"], dtype=desc_dtype),
        pt3d=np.array(data["pt3d"], dtype=np.float64),
        ref_view_index=ref_view_index,
        kp_pt2d=np.array(data["kp_pt2d"], dtype=np.float64),
        kp_index=int(data.get("kp_index", -1)),
        kp_uv=kp_uv,
    )


def _set_landmark_uv(lm: Landmark, view: ReferenceView) -> None:
    if view.viewport_w > 0 and view.viewport_h > 0:
        lm.kp_uv = lm.kp_pt2d / np.array(
            [view.viewport_w, view.viewport_h], dtype=np.float64)


def _landmark_display_pt2d(
    lm: Landmark, view: ReferenceView, vp_w: int, vp_h: int,
) -> np.ndarray:
    """Scale stored keypoint coords to the current camera viewport."""
    if lm.kp_uv is not None and vp_w > 0 and vp_h > 0:
        return lm.kp_uv * np.array([vp_w, vp_h], dtype=np.float64)
    if (view.viewport_w > 0 and view.viewport_h > 0
            and vp_w > 0 and vp_h > 0):
        return lm.kp_pt2d * np.array(
            [vp_w / view.viewport_w, vp_h / view.viewport_h],
            dtype=np.float64)
    return lm.kp_pt2d.copy()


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

        self._init_detector(prefer_sift=True)

    def _init_detector(self, prefer_sift: bool = True):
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
    def active_view_index(self) -> int:
        return self._active_view_index

    @property
    def landmark_count(self) -> int:
        return len(self.landmarks)

    @property
    def view_count(self) -> int:
        return len(self.reference_views)

    @staticmethod
    def poses_match(a: dict, b: dict,
                    pos_eps: float = 0.08, quat_eps: float = 0.02) -> bool:
        if np.linalg.norm(a["position"] - b["position"]) > pos_eps:
            return False
        dot = abs(float(np.dot(a["orientation"], b["orientation"])))
        return dot > 1.0 - quat_eps

    def find_view_at_pose(
        self, pose: dict, pos_eps: float = 0.08, quat_eps: float = 0.02,
    ) -> ReferenceView | None:
        for view in self.reference_views:
            if self.poses_match(pose, view.pose, pos_eps, quat_eps):
                return view
        return None

    def activate_view(self, index: int) -> ReferenceView | None:
        if index < 0 or index >= len(self.reference_views):
            return None
        self._active_view_index = index
        view = self.reference_views[index]
        self.clear_pending()
        return view

    def sync_picks_to_picker(
        self, picker, *, vp_w: int = 0, vp_h: int = 0,
    ) -> None:
        """Copy active view picks into picker for on-screen overlays."""
        view = self.active_view
        picker.picks.clear()
        picker.trackers.clear()
        picker.clear_pending_pt2d()
        if view is None:
            return
        for lm in view.picks:
            pick = {
                "pt2d": _landmark_display_pt2d(lm, view, vp_w, vp_h),
                "pt3d": lm.pt3d.copy(),
            }
            if lm.kp_uv is not None:
                pick["pt2d_uv"] = lm.kp_uv.copy()
            elif view.viewport_w > 0 and view.viewport_h > 0:
                pick["pt2d_uv"] = lm.kp_pt2d / np.array(
                    [view.viewport_w, view.viewport_h], dtype=np.float64)
            picker.picks.append(pick)
            picker.trackers.append(lm.pt3d.copy())

    def landmarks_for_view(self, index: int) -> list[Landmark]:
        if index < 0 or index >= len(self.reference_views):
            return []
        return self.reference_views[index].picks

    def _is_kp_mapped(self, view: ReferenceView, kp_index: int) -> bool:
        if kp_index < 0 or kp_index >= len(view.keypoints):
            return False
        kp = view.keypoints[kp_index]
        x, y = float(kp.pt[0]), float(kp.pt[1])
        max_dist = feature_matcher.SNAP_MAX_DIST
        for lm in view.picks:
            dx = float(lm.kp_pt2d[0]) - x
            dy = float(lm.kp_pt2d[1]) - y
            if (dx * dx + dy * dy) ** 0.5 <= max_dist:
                return True
        return False

    def _compute_view_features(
        self, view: ReferenceView, image_rgb: np.ndarray,
    ) -> None:
        kps, desc = feature_matcher.detect_and_compute(
            self.detector, image_rgb)
        view.keypoints = kps
        view.descriptors = desc
        self._remap_landmark_kp_indices(view)

    def _remap_landmark_kp_indices(self, view: ReferenceView) -> None:
        if not view.keypoints:
            for lm in view.picks:
                lm.kp_index = -1
            return
        for lm in view.picks:
            if (lm.kp_uv is not None
                    and view.viewport_w > 0 and view.viewport_h > 0):
                ref_x = float(lm.kp_uv[0] * view.viewport_w)
                ref_y = float(lm.kp_uv[1] * view.viewport_h)
            else:
                ref_x = float(lm.kp_pt2d[0])
                ref_y = float(lm.kp_pt2d[1])
            kp_idx, _ = feature_matcher.snap_to_nearest_keypoint(
                ref_x, ref_y, view.keypoints, max_dist=1e9,
            )
            lm.kp_index = kp_idx if kp_idx is not None else -1
            if lm.kp_index >= 0:
                kp = view.keypoints[lm.kp_index]
                lm.kp_pt2d = np.array([kp.pt[0], kp.pt[1]], dtype=np.float64)
                lm.descriptor = view.descriptors[lm.kp_index].copy()
                _set_landmark_uv(lm, view)

    def register_view(
        self,
        pose: dict,
        image_rgb: np.ndarray | None = None,
        *,
        vp_w: int = 0,
        vp_h: int = 0,
    ) -> ReferenceView:
        """Detect features at a new pose, or reactivate an existing view."""
        if image_rgb is None:
            notify("[FeatureMap] image_rgb required to register a view.")
            raise ValueError("image_rgb required to register a view")

        if vp_w <= 0 or vp_h <= 0:
            vp_h, vp_w = image_rgb.shape[:2]

        existing = self.find_view_at_pose(pose)
        if existing is not None:
            existing.viewport_w = vp_w
            existing.viewport_h = vp_h
            self._compute_view_features(existing, image_rgb)
            self.activate_view(existing.view_index)
            n_kp = len(existing.keypoints)
            n_picks = len(existing.picks)
            notify(f"[FeatureMap] View {existing.view_index + 1} reactivated "
                  f"({n_picks} pick(s), {n_kp} keypoint(s) recomputed).")
            return existing

        view = ReferenceView(
            view_index=len(self.reference_views),
            pose=pose,
            viewport_w=vp_w,
            viewport_h=vp_h,
        )
        self._compute_view_features(view, image_rgb)
        self.reference_views.append(view)
        self._active_view_index = view.view_index
        notify(f"[FeatureMap] View {view.view_index + 1} registered: "
              f"{len(view.keypoints)} keypoint(s) ({self.detector_name}).")
        return view

    def set_pending_keypoint(self, kp_index: int) -> bool:
        """Store descriptor for a snapped keypoint on the active reference view."""
        view = self.active_view
        if view is None:
            notify("[FeatureMap] Register a view with V first.")
            return False
        if kp_index < 0 or kp_index >= len(view.keypoints):
            notify("[FeatureMap] Invalid keypoint index.")
            return False
        if view.descriptors.size == 0:
            notify("[FeatureMap] No descriptors on active view.")
            return False
        if self._is_kp_mapped(view, kp_index):
            notify("[FeatureMap] Keypoint already mapped — pick another.")
            return False

        self.pending_kp_index = kp_index
        self.pending_descriptor = view.descriptors[kp_index].copy()
        kp = view.keypoints[kp_index]
        notify(f"[FeatureMap] Keypoint ({kp.pt[0]:.0f}, {kp.pt[1]:.0f}) "
              f"ready — click terrain in Global View.")
        return True

    def add_landmark(self, pt3d: np.ndarray) -> Landmark | None:
        """Complete landmark registration using pending descriptor + 3D point."""
        if self.pending_descriptor is None or self.pending_kp_index is None:
            notify("[FeatureMap] Snap to a keypoint in Camera View first.")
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
            kp_index=self.pending_kp_index,
        )
        _set_landmark_uv(lm, view)
        self.landmarks.append(lm)
        view.picks.append(lm)
        self._next_landmark_id += 1
        self.clear_pending()
        notify(f"[FeatureMap] Landmark #{lm.landmark_id} at {pt3d.round(3)} "
              f"(total {len(self.landmarks)}).")
        return lm

    def _rebuild_landmarks_flat(self):
        self.landmarks.clear()
        for view in self.reference_views:
            self.landmarks.extend(view.picks)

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
            notify(f"[FeatureMap] Need ≥4 landmarks, have {len(self.landmarks)}.")
            return []

        if query_descriptors.size == 0:
            notify("[FeatureMap] No features detected in current view.")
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

        notify(f"[FeatureMap] {len(correspondences)} match(es) from "
              f"{len(query_keypoints)} keypoint(s) ({self.detector_name}).")
        return correspondences

    def to_dict(self, terrain_meta: dict, heightmap_path: str | None) -> dict:
        # Only persist views carrying at least one completed 2D-3D landmark.
        # A view registered with V but never picked on is session-only state:
        # its keypoints are recomputed on revisit anyway, so an empty entry
        # would just be a pose taking up space in the map.
        kept = [view for view in self.reference_views if view.picks]

        # Dropping views leaves gaps, so renumber: view_index must stay equal
        # to the list position, which activate_view() and _open_feature_view()
        # both rely on after a reload.
        remap = {view.view_index: i for i, view in enumerate(kept)}

        views_out = []
        for new_index, view in enumerate(kept):
            views_out.append({
                "view_index": new_index,
                "pose": _pose_to_dict(view.pose),
                "viewport_w": view.viewport_w,
                "viewport_h": view.viewport_h,
                "picks": [_landmark_to_dict(lm) for lm in view.picks],
            })
        return {
            "version": _SCHEMA_VERSION,
            "heightmap_path": heightmap_path,
            "terrain": terrain_meta,
            "detector_name": self.detector_name,
            "norm_type": int(self.norm_type) if self.norm_type is not None else 0,
            # -1 when the active view was dropped for having no picks.
            "active_view_index": remap.get(self._active_view_index, -1),
            "next_landmark_id": self._next_landmark_id,
            "reference_views": views_out,
        }

    def from_dict(self, data: dict) -> bool:
        version = data.get("version")
        if version not in _SUPPORTED_SCHEMA_VERSIONS:
            notify(f"[FeatureMap] Unsupported schema version {version!r}.")
            return False

        saved_detector = data.get("detector_name", "")
        if saved_detector and saved_detector != self.detector_name:
            notify(f"[FeatureMap] Refusing to load map built with {saved_detector}; "
                  f"current detector is {self.detector_name}. "
                  f"Descriptors are incompatible — rebuild the map "
                  f"(register views + landmarks again) and re-save.")
            return False

        self.clear()
        self.reference_views.clear()

        for vdata in data.get("reference_views", []):
            view_index = int(vdata["view_index"])
            picks = [
                _landmark_from_dict(
                    pd, view_index, detector_name=self.detector_name)
                for pd in vdata.get("picks", [])
            ]
            view = ReferenceView(
                view_index=view_index,
                pose=_pose_from_dict(vdata["pose"]),
                picks=picks,
                viewport_w=int(vdata.get("viewport_w", 0)),
                viewport_h=int(vdata.get("viewport_h", 0)),
            )
            for lm in picks:
                if lm.kp_uv is None:
                    _set_landmark_uv(lm, view)
            self.reference_views.append(view)

        self._rebuild_landmarks_flat()
        self._next_landmark_id = int(data.get("next_landmark_id", len(self.landmarks)))
        self._active_view_index = int(data.get("active_view_index", -1))
        return True

    def save_to_json(self, path: str, terrain_meta: dict,
                     heightmap_path: str | None) -> bool:
        try:
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            payload = self.to_dict(terrain_meta, heightmap_path)
            fd, tmp_path = tempfile.mkstemp(
                dir=os.path.dirname(path) or ".", suffix=".tmp")
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    json.dump(payload, f, indent=2)
                os.replace(tmp_path, path)
            except Exception:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
                raise
            notify(f"[FeatureMap] Saved to {path}.")
            return True
        except OSError as exc:
            notify(f"[FeatureMap] Save failed: {exc}")
            return False

    def load_from_json(self, path: str, terrain_meta: dict) -> bool:
        if not os.path.isfile(path):
            return False
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, json.JSONDecodeError) as exc:
            notify(f"[FeatureMap] Load failed: {exc}")
            return False

        saved_terrain = data.get("terrain", {})
        for key in ("width", "depth"):
            if saved_terrain.get(key) != terrain_meta.get(key):
                notify(f"[FeatureMap] Terrain {key} mismatch — skipping load.")
                return False

        if not self.from_dict(data):
            return False

        n_views = self.view_count
        n_lm = self.landmark_count
        notify(f"[FeatureMap] Resumed from {path}: "
              f"{n_views} view(s), {n_lm} landmark(s).")
        return True
