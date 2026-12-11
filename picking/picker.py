"""
Manual 2D–3D correspondence picking and OpenCV solvePnP pose estimation.

Manual picking workflow
-----------------------
1. Click Camera View → store a 2D image point (OpenCV coords).
2. Click Global View on terrain → FBO color-pick resolves the 3D world point.
3. Repeat until ≥4 pairs, then call ``compute_pose()``.

FBO color-picking is used only for the Global View 3D click (orbit camera).

Pose estimation
---------------
When ≥4 correspondences exist, call ``compute_pose()``:
  • Builds the camera intrinsics matrix K from viewport dimensions + FOV.
  • Calls ``cv2.solvePnPRansac``, then refines the pose on the inliers.
  • Returns (rvec, tvec) and constructs an estimated Camera object.
"""

from collections.abc import Callable
from contextlib import contextmanager

import numpy as np
import cv2 # type: ignore
from OpenGL.GL import *
from OpenGL.GLU import *

from utils.user_messages import notify

from core.camera import Camera


# Feature matches contain many wrong pairs, and RANSAC can always "agree" on
# the 4-5 points it was fitted to, even from a place the map does not cover.
# Measured on map1: requiring 6 rejects nearly all bad poses (rare ones still
# reach 6), while requiring 7 starts losing many good captures.
FEATURE_MIN_INLIERS = 6


class Picker:
    """Manages manual 2D–3D correspondences and PnP pose estimation."""

    def __init__(self, fov_deg: float = 60.0):
        self.fov_deg  = fov_deg
        self.picks: list[dict] = []   # each: {pt2d, pt3d, pt2d_uv?}
        self.trackers: list[np.ndarray] = []   # 3D positions for red pillars
        self.pending_pt2d: np.ndarray | None = None
        self.pending_pt2d_uv: np.ndarray | None = None
        self.pending_pt2d_ray: np.ndarray | None = None

        # Pose estimation results
        self.true_camera: Camera | None    = None
        self.computed_camera: Camera | None = None
        self.rvec: np.ndarray | None        = None
        self.tvec: np.ndarray | None        = None
        self.inlier_indices: np.ndarray | None = None

        # Off-screen FBO for color picking
        self._fbo = None
        self._fbo_tex = None
        self._fbo_depth = None
        self._fbo_w = 0
        self._fbo_h = 0

    # FBO management

    def _ensure_fbo(self, w: int, h: int):
        if self._fbo is not None and self._fbo_w == w and self._fbo_h == h:
            return

        # Delete old FBO if resized
        if self._fbo is not None:
            glDeleteFramebuffers(1, [self._fbo])
            glDeleteTextures([self._fbo_tex])
            glDeleteRenderbuffers(1, [self._fbo_depth])

        self._fbo_w, self._fbo_h = w, h

        self._fbo     = glGenFramebuffers(1)
        self._fbo_tex = glGenTextures(1)
        self._fbo_depth = glGenRenderbuffers(1)

        glBindFramebuffer(GL_FRAMEBUFFER, self._fbo)

        # Color attachment
        glBindTexture(GL_TEXTURE_2D, self._fbo_tex)
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, w, h, 0,
                     GL_RGBA, GL_UNSIGNED_BYTE, None)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST)
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
                               GL_TEXTURE_2D, self._fbo_tex, 0)

        # Depth renderbuffer
        glBindRenderbuffer(GL_RENDERBUFFER, self._fbo_depth)
        glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH_COMPONENT24, w, h)
        glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT,
                                  GL_RENDERBUFFER, self._fbo_depth)

        status = glCheckFramebufferStatus(GL_FRAMEBUFFER)
        if status != GL_FRAMEBUFFER_COMPLETE:
            notify(f"[Picker] FBO not complete: {status:#010x}")

        glBindFramebuffer(GL_FRAMEBUFFER, 0)

    # picking

    @contextmanager
    def _offscreen(self, w: int, h: int):
        """Bind the picking FBO and restore the GL state it changes."""
        self._ensure_fbo(w, h)
        glPushAttrib(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT
                     | GL_ENABLE_BIT | GL_VIEWPORT_BIT)
        glBindFramebuffer(GL_FRAMEBUFFER, self._fbo)
        try:
            yield
        finally:
            glBindFramebuffer(GL_FRAMEBUFFER, 0)
            glPopAttrib()

    def _pick_face_at_pixel(self, mouse_x: int, mouse_y: int,
                            viewport_x: int, viewport_y: int,
                            viewport_w: int, viewport_h: int,
                            apply_view: Callable[[], None],
                            terrain,
                            fov_deg: float | None = None) -> int | None:
        """Return terrain face index under cursor, or None if no hit."""
        local_x = mouse_x - viewport_x
        local_y = mouse_y - viewport_y
        if not (0 <= local_x < viewport_w and 0 <= local_y < viewport_h):
            return None

        if fov_deg is None:
            fov_deg = self.fov_deg

        with self._offscreen(viewport_w, viewport_h):
            glViewport(0, 0, viewport_w, viewport_h)
            glClearColor(1.0, 1.0, 1.0, 1.0)
            glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
            glDisable(GL_LIGHTING)
            glDisable(GL_TEXTURE_2D)

            glMatrixMode(GL_PROJECTION)
            glPushMatrix()
            glLoadIdentity()
            aspect = viewport_w / max(viewport_h, 1)
            gluPerspective(fov_deg, aspect, 0.05, 1000.0)

            glMatrixMode(GL_MODELVIEW)
            glPushMatrix()
            apply_view()

            terrain.draw_for_picking()

            glPopMatrix()
            glMatrixMode(GL_PROJECTION)
            glPopMatrix()
            glMatrixMode(GL_MODELVIEW)

            pixel = glReadPixels(local_x, local_y, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE)

        if isinstance(pixel, (bytes, bytearray)):
            r, g, b, a = pixel
        else:
            try:
                r, g, b, a = pixel[0][0]
            except (TypeError, IndexError):
                r, g, b, a = pixel
        if r == 255 and g == 255 and b == 255:
            return None

        face_idx = int(r) | (int(g) << 8) | (int(b) << 16)
        if face_idx >= len(terrain.indices):
            notify(f"[Picker] Face index {face_idx} out of range.")
            return None

        return face_idx

    def pick_world_at_pixel(self, mouse_x: int, mouse_y: int,
                            viewport_x: int, viewport_y: int,
                            viewport_w: int, viewport_h: int,
                            apply_view: Callable[[], None],
                            terrain,
                            fov_deg: float,
                            plane_y: float) -> np.ndarray | None:
        """World point under cursor: terrain face center, or plane at ``plane_y``."""
        face_idx = self._pick_face_at_pixel(
            mouse_x, mouse_y,
            viewport_x, viewport_y, viewport_w, viewport_h,
            apply_view, terrain, fov_deg=fov_deg,
        )
        if face_idx is not None:
            return terrain.get_face_center(face_idx)

        return self.ray_plane_hit_at_pixel(
            mouse_x, mouse_y,
            viewport_x, viewport_y, viewport_w, viewport_h,
            apply_view, fov_deg, plane_y,
        )

    def ray_plane_hit_at_pixel(self, mouse_x: int, mouse_y: int,
                               viewport_x: int, viewport_y: int,
                               viewport_w: int, viewport_h: int,
                               apply_view: Callable[[], None],
                               fov_deg: float,
                               plane_y: float) -> np.ndarray | None:
        """Fast ray vs horizontal plane — no terrain FBO pick."""
        local_x = mouse_x - viewport_x
        local_y = mouse_y - viewport_y
        if not (0 <= local_x < viewport_w and 0 <= local_y < viewport_h):
            return None

        glMatrixMode(GL_PROJECTION)
        glPushMatrix()
        glLoadIdentity()
        aspect = viewport_w / max(viewport_h, 1)
        gluPerspective(fov_deg, aspect, 0.05, 2000.0)
        glMatrixMode(GL_MODELVIEW)
        glPushMatrix()
        apply_view()

        model = glGetDoublev(GL_MODELVIEW_MATRIX)
        proj = glGetDoublev(GL_PROJECTION_MATRIX)
        vp = (0, 0, viewport_w, viewport_h)

        win_near = gluUnProject(
            float(local_x), float(local_y), 0.0,
            model, proj, vp)
        win_far = gluUnProject(
            float(local_x), float(local_y), 1.0,
            model, proj, vp)
        glPopMatrix()
        glMatrixMode(GL_PROJECTION)
        glPopMatrix()
        glMatrixMode(GL_MODELVIEW)

        origin = np.array(win_near, dtype=np.float64)
        direction = np.array(win_far, dtype=np.float64) - origin
        dn = np.linalg.norm(direction)
        if dn < 1e-9:
            return None
        direction /= dn

        if abs(direction[1]) < 1e-9:
            return None
        t = (plane_y - origin[1]) / direction[1]
        if t < 0:
            return None
        return origin + t * direction

    def _intrinsics(self, vp_w: int, vp_h: int) -> tuple[float, float, float, float]:
        fx = fy = (vp_h / 2.0) / np.tan(np.radians(self.fov_deg / 2.0))
        return fx, fy, vp_w / 2.0, vp_h / 2.0

    def _pt2d_to_ray(self, pt2d: np.ndarray, vp_w: int, vp_h: int) -> np.ndarray | None:
        if vp_w <= 0 or vp_h <= 0:
            return None
        fx, fy, cx, cy = self._intrinsics(vp_w, vp_h)
        pt2d = np.asarray(pt2d, dtype=np.float64)
        return np.array([(pt2d[0] - cx) / fx, (pt2d[1] - cy) / fy], dtype=np.float64)

    def _ray_to_pt2d(self, ray: np.ndarray, vp_w: int, vp_h: int) -> np.ndarray:
        fx, fy, cx, cy = self._intrinsics(vp_w, vp_h)
        ray = np.asarray(ray, dtype=np.float64)
        return np.array([ray[0] * fx + cx, ray[1] * fy + cy], dtype=np.float64)

    @staticmethod
    def _normalize_pt2d(pt2d: np.ndarray, vp_w: int, vp_h: int) -> np.ndarray | None:
        if vp_w > 0 and vp_h > 0:
            return np.asarray(pt2d, dtype=np.float64) / np.array(
                [vp_w, vp_h], dtype=np.float64)
        return None

    @staticmethod
    def _scale_pt2d(uv: np.ndarray, vp_w: int, vp_h: int) -> np.ndarray:
        return np.asarray(uv, dtype=np.float64) * np.array(
            [vp_w, vp_h], dtype=np.float64)

    def _make_pick(self, pt2d: np.ndarray, pt3d: np.ndarray,
                   vp_w: int, vp_h: int) -> dict:
        pt2d = np.asarray(pt2d, dtype=np.float64)
        pick = {
            "pt2d": pt2d.copy(),
            "pt3d": np.asarray(pt3d, dtype=np.float64).copy(),
        }
        uv = self._normalize_pt2d(pt2d, vp_w, vp_h)
        if uv is not None:
            pick["pt2d_uv"] = uv
        ray = self._pt2d_to_ray(pt2d, vp_w, vp_h)
        if ray is not None:
            pick["pt2d_ray"] = ray
        if vp_w > 0 and vp_h > 0:
            pick["capture_vp_w"] = int(vp_w)
            pick["capture_vp_h"] = int(vp_h)
        return pick

    def _display_pt2d(self, pick: dict, vp_w: int, vp_h: int) -> np.ndarray:
        ray = pick.get("pt2d_ray")
        if ray is not None and vp_w > 0 and vp_h > 0:
            return self._ray_to_pt2d(ray, vp_w, vp_h)
        cap_w = int(pick.get("capture_vp_w", 0) or 0)
        cap_h = int(pick.get("capture_vp_h", 0) or 0)
        if cap_w > 0 and cap_h > 0 and vp_w > 0 and vp_h > 0:
            derived = self._pt2d_to_ray(pick["pt2d"], cap_w, cap_h)
            if derived is not None:
                return self._ray_to_pt2d(derived, vp_w, vp_h)
        uv = pick.get("pt2d_uv")
        if uv is not None and vp_w > 0 and vp_h > 0:
            return self._scale_pt2d(uv, vp_w, vp_h)
        return pick["pt2d"].copy()

    def _gl_local_from_pick(self, pick: dict, vp_w: int, vp_h: int) -> np.ndarray:
        """Camera-viewport GL coords (origin bottom-left) for overlay drawing."""
        pt2d = self._display_pt2d(pick, vp_w, vp_h)
        return np.array([pt2d[0], vp_h - 1 - pt2d[1]], dtype=np.float64)

    def set_pending_pt2d(self, pt2d: np.ndarray, viewport_w: int, viewport_h: int):
        """Store a pending 2D point with normalized viewport coords for resize."""
        self.pending_pt2d = np.asarray(pt2d, dtype=np.float64)
        self.pending_pt2d_uv = self._normalize_pt2d(
            self.pending_pt2d, viewport_w, viewport_h)
        self.pending_pt2d_ray = self._pt2d_to_ray(
            self.pending_pt2d, viewport_w, viewport_h)

    def clear_pending_pt2d(self):
        self.pending_pt2d = None
        self.pending_pt2d_uv = None
        self.pending_pt2d_ray = None

    def pick_2d(self, local_x: int, local_y: int,
                viewport_w: int, viewport_h: int) -> bool:
        """Store a pending 2D point from Camera View (OpenCV image coords)."""
        cv_y = float(viewport_h - 1 - local_y)
        self.set_pending_pt2d(
            np.array([float(local_x), cv_y], dtype=np.float64),
            viewport_w, viewport_h)
        notify(f"[Picker] 2D point set ({self.pending_pt2d[0]:.0f}, "
              f"{self.pending_pt2d[1]:.0f}) — click terrain in Global View.")
        return True

    def pick_3d(self, mouse_x: int, mouse_y: int,
                viewport_x: int, viewport_y: int,
                viewport_w: int, viewport_h: int,
                apply_view: Callable[[], None],
                terrain,
                fov_deg: float | None = None) -> bool:
        """Complete a correspondence using pending 2D + Global View 3D click."""
        if self.pending_pt2d is None:
            notify("[Picker] Pick a 2D point in Camera View first.")
            return False

        face_idx = self._pick_face_at_pixel(
            mouse_x, mouse_y,
            viewport_x, viewport_y, viewport_w, viewport_h,
            apply_view, terrain, fov_deg=fov_deg,
        )
        if face_idx is None:
            notify("[Picker] No terrain under cursor in Global View.")
            return False

        pt3d = terrain.get_face_center(face_idx)
        pt2d = self.pending_pt2d.copy()
        self.clear_pending_pt2d()

        pick = self._make_pick(pt2d, pt3d, viewport_w, viewport_h)
        self.picks.append(pick)
        self.trackers.append(pt3d.copy())
        notify(f"[Picker] Pick #{len(self.picks)}: "
              f"2D=({pt2d[0]:.0f},{pt2d[1]:.0f})  "
              f"3D={pt3d.round(3)}")
        return True

    @staticmethod
    def _copy_camera(cam: Camera | None) -> Camera | None:
        if cam is None:
            return None
        copy = Camera()
        copy.set_pose(cam.get_pose())
        return copy

    def snapshot(self, viewport_w: int = 0, viewport_h: int = 0) -> dict:
        """Deep-copy pick state for per-pose storage."""
        return {
            "picks": [
                {
                    "pt2d": p["pt2d"].copy(),
                    "pt3d": p["pt3d"].copy(),
                    **({"pt2d_uv": p["pt2d_uv"].copy()}
                       if "pt2d_uv" in p else {}),
                    **({"pt2d_ray": p["pt2d_ray"].copy()}
                       if "pt2d_ray" in p else {}),
                    **({"capture_vp_w": int(p["capture_vp_w"])}
                       if "capture_vp_w" in p else {}),
                    **({"capture_vp_h": int(p["capture_vp_h"])}
                       if "capture_vp_h" in p else {}),
                }
                for p in self.picks
            ],
            "trackers": [t.copy() for t in self.trackers],
            "pending_pt2d": (
                self.pending_pt2d.copy()
                if self.pending_pt2d is not None else None
            ),
            "pending_pt2d_uv": (
                self.pending_pt2d_uv.copy()
                if self.pending_pt2d_uv is not None else None
            ),
            "pending_pt2d_ray": (
                self.pending_pt2d_ray.copy()
                if self.pending_pt2d_ray is not None else None
            ),
            "viewport_w": int(viewport_w),
            "viewport_h": int(viewport_h),
            "true_camera":    self._copy_camera(self.true_camera),
            "computed_camera": self._copy_camera(self.computed_camera),
            "rvec": self.rvec.copy() if self.rvec is not None else None,
            "tvec": self.tvec.copy() if self.tvec is not None else None,
        }

    def restore(self, state: dict | None, *, quiet: bool = False):
        """Replace live pick state from a snapshot; None clears everything."""
        if state is None:
            self.picks.clear()
            self.trackers.clear()
            self.clear_pending_pt2d()
            self.true_camera = None
            self.computed_camera = None
            self.rvec = None
            self.tvec = None
            self.inlier_indices = None
            if not quiet:
                notify("[Picker] Picks cleared.")
            return

        self.picks = []
        cap_w = int(state.get("viewport_w", 0) or 0)
        cap_h = int(state.get("viewport_h", 0) or 0)
        for p in state.get("picks", []):
            pick = {
                "pt2d": p["pt2d"].copy(),
                "pt3d": p["pt3d"].copy(),
                **({"pt2d_uv": p["pt2d_uv"].copy()}
                   if "pt2d_uv" in p else {}),
                **({"pt2d_ray": p["pt2d_ray"].copy()}
                   if "pt2d_ray" in p else {}),
                **({"capture_vp_w": int(p["capture_vp_w"])}
                   if "capture_vp_w" in p else {}),
                **({"capture_vp_h": int(p["capture_vp_h"])}
                   if "capture_vp_h" in p else {}),
            }
            if "pt2d_uv" not in pick:
                src_w = int(pick.get("capture_vp_w", 0) or cap_w)
                src_h = int(pick.get("capture_vp_h", 0) or cap_h)
                uv = self._normalize_pt2d(pick["pt2d"], src_w, src_h)
                if uv is not None:
                    pick["pt2d_uv"] = uv
            if "pt2d_ray" not in pick:
                src_w = int(pick.get("capture_vp_w", 0) or cap_w)
                src_h = int(pick.get("capture_vp_h", 0) or cap_h)
                ray = self._pt2d_to_ray(pick["pt2d"], src_w, src_h)
                if ray is not None:
                    pick["pt2d_ray"] = ray
            self.picks.append(pick)
        self.trackers = [t.copy() for t in state.get("trackers", [])]
        self.pending_pt2d = (
            state["pending_pt2d"].copy()
            if state.get("pending_pt2d") is not None else None
        )
        self.pending_pt2d_uv = (
            state["pending_pt2d_uv"].copy()
            if state.get("pending_pt2d_uv") is not None else None
        )
        self.pending_pt2d_ray = (
            state["pending_pt2d_ray"].copy()
            if state.get("pending_pt2d_ray") is not None else None
        )
        self.true_camera     = self._copy_camera(state.get("true_camera"))
        self.computed_camera = self._copy_camera(state.get("computed_camera"))
        self.rvec = state["rvec"].copy() if state.get("rvec") is not None else None
        self.tvec = state["tvec"].copy() if state.get("tvec") is not None else None
        self.inlier_indices = None

    def clear(self):
        self.restore(None)

    def auto_pick_spheres(self, sphere_trackers, terrain,
                          apply_view: Callable[[], None],
                          vp_w: int, vp_h: int) -> int:
        """
        Render ID-colored spheres from the user camera into the FBO,
        with terrain depth occlusion, read the color buffer, and build
        2D–3D correspondences.

        Returns the number of visible (unoccluded) spheres detected.
        """
        self.picks.clear()
        self.trackers.clear()
        self.clear_pending_pt2d()

        with self._offscreen(vp_w, vp_h):
            glViewport(0, 0, vp_w, vp_h)
            glClearColor(1.0, 1.0, 1.0, 1.0)
            glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)

            glMatrixMode(GL_PROJECTION)
            glPushMatrix()
            glLoadIdentity()
            aspect = vp_w / max(vp_h, 1)
            gluPerspective(self.fov_deg, aspect, 0.05, 1000.0)

            glMatrixMode(GL_MODELVIEW)
            glPushMatrix()
            apply_view()

            glEnable(GL_DEPTH_TEST)
            glDepthFunc(GL_LESS)

            # Pass A: terrain depth-only (occluder)
            glColorMask(GL_FALSE, GL_FALSE, GL_FALSE, GL_FALSE)
            glDisable(GL_LIGHTING)
            terrain.draw()
            glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE)

            # Pass B: ID-colored spheres (depth-tested against terrain)
            sphere_trackers.draw_for_picking()

            glPopMatrix()
            glMatrixMode(GL_PROJECTION)
            glPopMatrix()
            glMatrixMode(GL_MODELVIEW)

            buf = glReadPixels(0, 0, vp_w, vp_h, GL_RGBA, GL_UNSIGNED_BYTE)

        pixels = np.frombuffer(buf, dtype=np.uint8).reshape(vp_h, vp_w, 4)
        pixels = np.flipud(pixels)

        r = pixels[:, :, 0]
        g = pixels[:, :, 1]
        b = pixels[:, :, 2]
        mask = ~((r == 255) & (g == 255) & (b == 255))

        if not np.any(mask):
            notify("[Picker] No tracker spheres visible in Camera View.")
            return 0

        ids_full = (
            r.astype(np.int64)
            + g.astype(np.int64) * 256
            + b.astype(np.int64) * 256 * 256
        )
        num_spheres = len(sphere_trackers)

        for sphere_id in np.unique(ids_full[mask]):
            sid = int(sphere_id)
            if sid < 0 or sid >= num_spheres:
                continue
            id_mask = mask & (ids_full == sid)
            ys, xs = np.where(id_mask)
            cx = float(xs.mean())
            cv_y = float(ys.mean())
            pt3d = sphere_trackers.positions[sid]
            self.picks.append(self._make_pick(
                np.array([cx, cv_y], dtype=np.float64), pt3d, vp_w, vp_h))

        notify(f"[Picker] Auto-picked {len(self.picks)} sphere(s) from color buffer.")
        return len(self.picks)

    def set_correspondences(self, correspondences: list[dict], *,
                            viewport_w: int = 0, viewport_h: int = 0):
        """Replace picks from feature-matching correspondences."""
        self.picks.clear()
        self.trackers.clear()
        self.clear_pending_pt2d()
        for c in correspondences:
            pt2d = c["pt2d"].copy()
            pick = {"pt2d": pt2d, "pt3d": c["pt3d"].copy()}
            uv = c.get("pt2d_uv")
            if uv is not None:
                pick["pt2d_uv"] = np.asarray(uv, dtype=np.float64)
            else:
                norm = self._normalize_pt2d(pt2d, viewport_w, viewport_h)
                if norm is not None:
                    pick["pt2d_uv"] = norm
            ray = c.get("pt2d_ray")
            if ray is not None:
                pick["pt2d_ray"] = np.asarray(ray, dtype=np.float64)
            elif viewport_w > 0 and viewport_h > 0:
                derived = self._pt2d_to_ray(pt2d, viewport_w, viewport_h)
                if derived is not None:
                    pick["pt2d_ray"] = derived
            if viewport_w > 0 and viewport_h > 0:
                pick["capture_vp_w"] = int(viewport_w)
                pick["capture_vp_h"] = int(viewport_h)
            self.picks.append(pick)
            self.trackers.append(c["pt3d"].copy())

    # pose estimation

    def compute_pose(self, viewport_w: int, viewport_h: int,
                     *, reproj_thresh: float = 8.0,
                     min_inliers: int = 4) -> Camera | None:
        """
        Estimate camera pose with RANSAC-filtered PnP.

        Pipeline:
          1. ``cv2.solvePnPRansac`` to find a consensus set of inliers.
          2. Reject the result if fewer than ``min_inliers`` agree.
          3. Refine the pose on the inliers only (``solvePnPRefineLM``).
          4. Report inlier count + reprojection error over inliers.

        Returns an estimated Camera, or None if no reliable pose was found.
        """
        # A failed attempt must not leave an older result looking current.
        self.inlier_indices = None
        self.computed_camera = None
        self.rvec = None
        self.tvec = None

        n = len(self.picks)
        if n < 4:
            notify(f"[Picker] Need ≥4 picks, have {n}.")
            return None

        # Accumulate arrays
        pts3d = np.array([p["pt3d"] for p in self.picks],
                         dtype=np.float64)          # (N, 3)
        pts2d = np.array(
            [self._display_pt2d(p, viewport_w, viewport_h) for p in self.picks],
            dtype=np.float64)          # (N, 2)

        # Build intrinsics matrix from FOV and viewport dimensions
        fx = fy = (viewport_h / 2.0) / np.tan(np.radians(self.fov_deg / 2.0))
        cx = viewport_w / 2.0
        cy = viewport_h / 2.0
        K  = np.array([[fx, 0, cx],
                       [0, fy, cy],
                       [0,  0,  1]], dtype=np.float64)
        dist = np.zeros((4, 1), dtype=np.float64)

        # OpenCV expects object points in (N,1,3) or (N,3)
        # 2D points must be in image space (origin top-left, Y down)
        obj_pts = pts3d.reshape(-1, 1, 3)
        img_pts = pts2d.reshape(-1, 1, 2)

        success, rvec, tvec, inliers = cv2.solvePnPRansac(
            obj_pts, img_pts, K, dist,
            iterationsCount=200,
            reprojectionError=reproj_thresh,
            confidence=0.99,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )

        if not success or inliers is None:
            notify("[Picker] solvePnPRansac found no consensus — pose rejected.")
            return None

        inlier_idx = np.asarray(inliers, dtype=np.int32).flatten()
        n_in = int(inlier_idx.size)
        if n_in < min_inliers:
            notify(f"[Picker] Only {n_in}/{n} RANSAC inlier(s) "
                  f"(need ≥{min_inliers}) — pose rejected as unreliable.")
            return None

        # Refine the pose using ONLY the RANSAC inliers
        obj_in = obj_pts[inlier_idx]
        img_in = img_pts[inlier_idx]
        try:
            rvec, tvec = cv2.solvePnPRefineLM(obj_in, img_in, K, dist, rvec, tvec)
        except cv2.error as exc:
            notify(f"[Picker] Inlier refinement skipped ({exc}).")

        self.rvec = rvec
        self.tvec = tvec
        self.inlier_indices = inlier_idx

        cam = Camera()
        cam.set_from_rvec_tvec(rvec, tvec)
        self.computed_camera = cam

        # Reprojection error over inliers only (the points actually trusted)
        proj, _ = cv2.projectPoints(obj_in, rvec, tvec, K, dist)
        errs = np.linalg.norm(
            proj.reshape(-1, 2) - pts2d[inlier_idx], axis=1)
        notify(f"[Picker] Pose computed from {n_in}/{n} RANSAC inlier(s). "
              f"Inlier reprojection error: mean {errs.mean():.2f} px "
              f"(max {errs.max():.2f} px)")
        notify(f"  rvec={rvec.T.round(4)}")
        notify(f"  tvec={tvec.T.round(4)}")
        notify(f"  est. position={cam.position.round(4)}")

        return cam

    # rendering trackers

    def draw_trackers(self, terrain_min_y: float = 0.0):
        """Draw a red pillar at each picked 3D point."""
        glDisable(GL_LIGHTING)
        for pt in self.trackers:
            glColor3f(1.0, 0.1, 0.1)
            # Vertical line from ground to slightly above the point
            glLineWidth(3.0)
            glBegin(GL_LINES)
            glVertex3f(pt[0], terrain_min_y, pt[2])
            glVertex3f(pt[0], pt[1] + 0.5,  pt[2])
            glEnd()
            glLineWidth(1.0)

            # Dot
            glPointSize(10.0)
            glColor3f(1.0, 0.8, 0.0)
            glBegin(GL_POINTS)
            glVertex3fv(pt.astype(np.float32))
            glEnd()
            glPointSize(1.0)

    def draw_2d_markers(self, win_w: int, win_h: int,
                        vp_x: int, vp_y: int, vp_w: int, vp_h: int,
                        *, show: bool = True):
        """Draw crosses at 2D pick locations in Camera View."""
        if not show or vp_w <= 0 or vp_h <= 0:
            return

        markers: list[tuple[np.ndarray, tuple[float, float, float]]] = []
        for p in self.picks:
            markers.append((self._gl_local_from_pick(p, vp_w, vp_h),
                            (0.2, 1.0, 0.2)))
        if self.pending_pt2d is not None:
            if self.pending_pt2d_ray is not None:
                pt2d = self._ray_to_pt2d(self.pending_pt2d_ray, vp_w, vp_h)
                pending = np.array([pt2d[0], vp_h - 1 - pt2d[1]], dtype=np.float64)
            elif self.pending_pt2d_uv is not None:
                pt2d = self._scale_pt2d(self.pending_pt2d_uv, vp_w, vp_h)
                pending = np.array([pt2d[0], vp_h - 1 - pt2d[1]], dtype=np.float64)
            else:
                pending = np.array([
                    self.pending_pt2d[0],
                    vp_h - 1 - self.pending_pt2d[1],
                ], dtype=np.float64)
            markers.append((pending, (1.0, 0.9, 0.1)))

        if not markers:
            return

        glViewport(vp_x, vp_y, vp_w, vp_h)
        glMatrixMode(GL_PROJECTION)
        glPushMatrix()
        glLoadIdentity()
        gluOrtho2D(0, vp_w, 0, vp_h)
        glMatrixMode(GL_MODELVIEW)
        glPushMatrix()
        glLoadIdentity()

        glDisable(GL_DEPTH_TEST)
        glDisable(GL_LIGHTING)
        glLineWidth(2.0)
        half_len = 8.0

        for local_pos, color in markers:
            cx = float(local_pos[0])
            cy = float(local_pos[1])
            glColor3f(*color)
            glBegin(GL_LINES)
            glVertex2f(cx - half_len, cy)
            glVertex2f(cx + half_len, cy)
            glVertex2f(cx, cy - half_len)
            glVertex2f(cx, cy + half_len)
            glEnd()

        glLineWidth(1.0)
        glPopMatrix()
        glMatrixMode(GL_PROJECTION)
        glPopMatrix()
        glMatrixMode(GL_MODELVIEW)

    # camera glyph helpers

    @staticmethod
    def draw_camera_glyph(cam: Camera, color: tuple, label: str = ""):
        """Draw a simple camera frustum glyph at the given pose."""
        Picker._draw_camera_glyph_impl(cam, color, line_width=2.0)

    @staticmethod
    def draw_camera_glyph_from_pose(pose: dict, color: tuple,
                                    *, line_width: float = 2.0):
        """Draw a camera frustum glyph from a stored pose dict."""
        cam = Camera()
        cam.set_pose(pose)
        Picker._draw_camera_glyph_impl(cam, color, line_width=line_width)

    @staticmethod
    def _draw_camera_glyph_impl(cam: Camera, color: tuple,
                                *, line_width: float = 2.0):
        """Shared frustum wireframe drawing."""
        pos = cam.position.astype(np.float32)
        fwd = (cam.forward * 0.6).astype(np.float32)
        rgt = (cam.right   * 0.3).astype(np.float32)
        up_ = (cam.up      * 0.2).astype(np.float32)

        tip   = pos + fwd
        bl    = tip - rgt - up_
        br    = tip + rgt - up_
        tl    = tip - rgt + up_
        tr    = tip + rgt + up_

        glColor3f(*color)
        glLineWidth(line_width)
        glBegin(GL_LINES)
        for corner in [bl, br, tl, tr]:
            glVertex3fv(pos)
            glVertex3fv(corner.astype(np.float32))
        # Rectangle at tip
        for a, b in [(bl, br), (br, tr), (tr, tl), (tl, bl)]:
            glVertex3fv(a.astype(np.float32))
            glVertex3fv(b.astype(np.float32))
        glEnd()
        glLineWidth(1.0)
