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
  • Calls ``cv2.solvePnPRansac``; falls back to ``cv2.solvePnP`` (ITERATIVE).
  • Returns (rvec, tvec) and constructs an estimated Camera object.
"""

from collections.abc import Callable

import numpy as np
import cv2 # type: ignore
from OpenGL.GL import *
from OpenGL.GLU import *

from core.camera import Camera


class Picker:
    """Manages manual 2D–3D correspondences and PnP pose estimation."""

    def __init__(self, fov_deg: float = 60.0):
        self.fov_deg  = fov_deg
        self.picks: list[dict] = []   # each: {pt2d, pt3d}
        self.trackers: list[np.ndarray] = []   # 3D positions for red pillars
        self.pending_pt2d: np.ndarray | None = None

        # Pose estimation results
        self.true_camera: Camera | None    = None
        self.computed_camera: Camera | None = None
        self.rvec: np.ndarray | None        = None
        self.tvec: np.ndarray | None        = None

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
            print(f"[Picker] FBO not complete: {status:#010x}")

        glBindFramebuffer(GL_FRAMEBUFFER, 0)

    # picking

    def _pick_face_at_pixel(self, mouse_x: int, mouse_y: int,
                            viewport_x: int, viewport_y: int,
                            viewport_w: int, viewport_h: int,
                            apply_view: Callable[[], None],
                            terrain) -> int | None:
        """Return terrain face index under cursor, or None if no hit."""
        local_x = mouse_x - viewport_x
        local_y = mouse_y - viewport_y
        if not (0 <= local_x < viewport_w and 0 <= local_y < viewport_h):
            return None

        self._ensure_fbo(viewport_w, viewport_h)

        glBindFramebuffer(GL_FRAMEBUFFER, self._fbo)
        glViewport(0, 0, viewport_w, viewport_h)
        glClearColor(1.0, 1.0, 1.0, 1.0)
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        glDisable(GL_LIGHTING)
        glDisable(GL_TEXTURE_2D)

        glMatrixMode(GL_PROJECTION)
        glPushMatrix()
        glLoadIdentity()
        aspect = viewport_w / max(viewport_h, 1)
        gluPerspective(self.fov_deg, aspect, 0.05, 1000.0)

        glMatrixMode(GL_MODELVIEW)
        glPushMatrix()
        apply_view()

        terrain.draw_for_picking()

        glPopMatrix()
        glMatrixMode(GL_PROJECTION)
        glPopMatrix()
        glMatrixMode(GL_MODELVIEW)

        pixel = glReadPixels(local_x, local_y, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE)
        glBindFramebuffer(GL_FRAMEBUFFER, 0)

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
            print(f"[Picker] Face index {face_idx} out of range.")
            return None

        return face_idx

    def pick_2d(self, local_x: int, local_y: int, viewport_h: int) -> bool:
        """Store a pending 2D point from Camera View (OpenCV image coords)."""
        cv_y = float(viewport_h - 1 - local_y)
        self.pending_pt2d = np.array([float(local_x), cv_y], dtype=np.float64)
        print(f"[Picker] 2D point set ({self.pending_pt2d[0]:.0f}, "
              f"{self.pending_pt2d[1]:.0f}) — click terrain in Global View.")
        return True

    def get_3d_point(self, screen_x: int, screen_y: int,
                     viewport_x: int, viewport_y: int,
                     viewport_w: int, viewport_h: int,
                     apply_view: Callable[[], None],
                     terrain) -> np.ndarray | None:
        """Return 3D world point under (screen_x, screen_y), or None."""
        face_idx = self._pick_face_at_pixel(
            screen_x, screen_y,
            viewport_x, viewport_y, viewport_w, viewport_h,
            apply_view, terrain,
        )
        if face_idx is None:
            return None
        return terrain.get_face_center(face_idx)

    def get_3d_points_from_camera_keypoints(
            self, pts2d_cv: np.ndarray,
            apply_view: Callable[[], None],
            terrain,
            vp_w: int, vp_h: int) -> list[dict]:
        """
        Map OpenCV 2D keypoints (origin top-left, Y down) to 3D terrain points
        using a single camera-view picking render pass.

        Returns list of {pt2d, pt3d, desc_index}.
        """
        if pts2d_cv is None or len(pts2d_cv) == 0:
            return []

        self._ensure_fbo(vp_w, vp_h)
        glBindFramebuffer(GL_FRAMEBUFFER, self._fbo)
        glViewport(0, 0, vp_w, vp_h)
        glClearColor(1.0, 1.0, 1.0, 1.0)
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        glDisable(GL_LIGHTING)
        glDisable(GL_TEXTURE_2D)

        glMatrixMode(GL_PROJECTION)
        glPushMatrix()
        glLoadIdentity()
        aspect = vp_w / max(vp_h, 1)
        gluPerspective(self.fov_deg, aspect, 0.05, 1000.0)

        glMatrixMode(GL_MODELVIEW)
        glPushMatrix()
        apply_view()
        terrain.draw_for_picking()

        glPopMatrix()
        glMatrixMode(GL_PROJECTION)
        glPopMatrix()
        glMatrixMode(GL_MODELVIEW)

        buf = glReadPixels(0, 0, vp_w, vp_h, GL_RGBA, GL_UNSIGNED_BYTE)
        glBindFramebuffer(GL_FRAMEBUFFER, 0)

        pixels = np.frombuffer(buf, dtype=np.uint8).reshape(vp_h, vp_w, 4)
        pixels = np.flipud(pixels)

        results: list[dict] = []
        for i, pt in enumerate(pts2d_cv):
            x = int(round(float(pt[0])))
            y = int(round(float(pt[1])))
            if not (0 <= x < vp_w and 0 <= y < vp_h):
                continue
            r, g, b, _ = pixels[y, x]
            if r == 255 and g == 255 and b == 255:
                continue
            face_idx = int(r) | (int(g) << 8) | (int(b) << 16)
            if face_idx >= len(terrain.indices):
                continue
            pt3d = terrain.get_face_center(face_idx)
            results.append({
                "pt2d": np.array([float(x), float(y)], dtype=np.float64),
                "pt3d": pt3d.copy(),
                "desc_index": i,
            })
        return results

    def pick_3d(self, mouse_x: int, mouse_y: int,
                viewport_x: int, viewport_y: int,
                viewport_w: int, viewport_h: int,
                apply_view: Callable[[], None],
                terrain) -> bool:
        """Complete a correspondence using pending 2D + Global View 3D click."""
        if self.pending_pt2d is None:
            print("[Picker] Pick a 2D point in Camera View first.")
            return False

        pt3d = self.get_3d_point(
            mouse_x, mouse_y,
            viewport_x, viewport_y, viewport_w, viewport_h,
            apply_view, terrain,
        )
        if pt3d is None:
            print("[Picker] No terrain under cursor in Global View.")
            return False
        pt2d = self.pending_pt2d.copy()
        self.pending_pt2d = None

        self.picks.append({"pt2d": pt2d, "pt3d": pt3d.copy()})
        self.trackers.append(pt3d.copy())
        print(f"[Picker] Pick #{len(self.picks)}: "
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

    def snapshot(self) -> dict:
        """Deep-copy pick state for per-pose storage."""
        return {
            "picks": [
                {"pt2d": p["pt2d"].copy(), "pt3d": p["pt3d"].copy()}
                for p in self.picks
            ],
            "trackers": [t.copy() for t in self.trackers],
            "pending_pt2d": (
                self.pending_pt2d.copy()
                if self.pending_pt2d is not None else None
            ),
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
            self.pending_pt2d = None
            self.true_camera = None
            self.computed_camera = None
            self.rvec = None
            self.tvec = None
            if not quiet:
                print("[Picker] Picks cleared.")
            return

        self.picks = [
            {"pt2d": p["pt2d"].copy(), "pt3d": p["pt3d"].copy()}
            for p in state["picks"]
        ]
        self.trackers = [t.copy() for t in state["trackers"]]
        self.pending_pt2d = (
            state["pending_pt2d"].copy()
            if state.get("pending_pt2d") is not None else None
        )
        self.true_camera     = self._copy_camera(state.get("true_camera"))
        self.computed_camera = self._copy_camera(state.get("computed_camera"))
        self.rvec = state["rvec"].copy() if state.get("rvec") is not None else None
        self.tvec = state["tvec"].copy() if state.get("tvec") is not None else None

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
        self.pending_pt2d = None

        self._ensure_fbo(vp_w, vp_h)

        glBindFramebuffer(GL_FRAMEBUFFER, self._fbo)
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
        glBindFramebuffer(GL_FRAMEBUFFER, 0)

        pixels = np.frombuffer(buf, dtype=np.uint8).reshape(vp_h, vp_w, 4)
        pixels = np.flipud(pixels)

        r = pixels[:, :, 0]
        g = pixels[:, :, 1]
        b = pixels[:, :, 2]
        mask = ~((r == 255) & (g == 255) & (b == 255))

        if not np.any(mask):
            print("[Picker] No tracker spheres visible in Camera View.")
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
            self.picks.append({
                "pt2d": np.array([cx, cv_y], dtype=np.float64),
                "pt3d": pt3d.copy(),
            })

        print(f"[Picker] Auto-picked {len(self.picks)} sphere(s) from color buffer.")
        return len(self.picks)

    # pose estimation

    def compute_pose(self, viewport_w: int, viewport_h: int) -> Camera | None:
        """
        Run cv2.solvePnP with the accumulated picks.
        Returns an estimated Camera, or None if insufficient data.
        """
        if len(self.picks) < 4:
            print(f"[Picker] Need ≥4 picks, have {len(self.picks)}.")
            return None

        # Accumulate arrays
        pts3d = np.array([p["pt3d"] for p in self.picks],
                         dtype=np.float64)          # (N, 3)
        pts2d = np.array([p["pt2d"] for p in self.picks],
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
            reprojectionError=8.0,
            confidence=0.99,
        )

        if not success:
            # Fall back to solvePnP
            success, rvec, tvec = cv2.solvePnP(
                obj_pts, img_pts, K, dist,
                flags=cv2.SOLVEPNP_ITERATIVE,
            )

        if not success:
            print("[Picker] solvePnP failed.")
            return None

        self.rvec = rvec
        self.tvec = tvec

        cam = Camera()
        cam.set_from_rvec_tvec(rvec, tvec)
        self.computed_camera = cam

        # Compute reprojection error for diagnostics
        proj, _ = cv2.projectPoints(obj_pts, rvec, tvec, K, dist)
        errs = np.linalg.norm(proj.reshape(-1, 2) - pts2d, axis=1)
        print(f"[Picker] Pose computed. "
              f"Mean reprojection error: {errs.mean():.2f} px  "
              f"(max {errs.max():.2f} px)")
        print(f"  rvec={rvec.T.round(4)}")
        print(f"  tvec={tvec.T.round(4)}")
        print(f"  est. position={cam.position.round(4)}")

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
        if not show:
            return

        markers: list[tuple[np.ndarray, tuple[float, float, float]]] = []
        for p in self.picks:
            markers.append((p["pt2d"], (0.2, 1.0, 0.2)))
        if self.pending_pt2d is not None:
            markers.append((self.pending_pt2d, (1.0, 0.9, 0.1)))

        if not markers:
            return

        glViewport(0, 0, win_w, win_h)
        glMatrixMode(GL_PROJECTION)
        glPushMatrix()
        glLoadIdentity()
        gluOrtho2D(0, win_w, 0, win_h)
        glMatrixMode(GL_MODELVIEW)
        glPushMatrix()
        glLoadIdentity()

        glDisable(GL_DEPTH_TEST)
        glDisable(GL_LIGHTING)
        glLineWidth(2.0)
        half_len = 8.0

        for pt2d, color in markers:
            local_x = pt2d[0]
            local_gl_y = vp_h - 1 - pt2d[1]
            cx = vp_x + local_x
            cy = vp_y + local_gl_y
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

    def draw_feature_matches(self, win_w: int, win_h: int,
                             vp_x: int, vp_y: int, vp_w: int, vp_h: int,
                             matches: list[dict],
                             true_cam: Camera | None = None,
                             computed_cam: Camera | None = None):
        """Draw matched feature points and true vs computed reprojection lines."""
        if not matches:
            return

        fx = fy = (vp_h / 2.0) / np.tan(np.radians(self.fov_deg / 2.0))
        cx, cy = vp_w / 2.0, vp_h / 2.0
        K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
        dist = np.zeros((4, 1), dtype=np.float64)

        glViewport(0, 0, win_w, win_h)
        glMatrixMode(GL_PROJECTION)
        glPushMatrix()
        glLoadIdentity()
        gluOrtho2D(0, win_w, 0, win_h)
        glMatrixMode(GL_MODELVIEW)
        glPushMatrix()
        glLoadIdentity()

        glDisable(GL_DEPTH_TEST)
        glDisable(GL_LIGHTING)
        glLineWidth(1.5)

        for m in matches:
            pt2d = m["pt2d"]
            cx_pt = vp_x + pt2d[0]
            cy_pt = vp_y + (vp_h - 1 - pt2d[1])

            if true_cam is not None and computed_cam is not None:
                pt3d = m["pt3d"].reshape(1, 1, 3)
                r_true, t_true = true_cam.get_rotation_vector(), true_cam.get_translation_vector()
                r_comp, t_comp = (computed_cam.get_rotation_vector(),
                                  computed_cam.get_translation_vector())
                proj_true, _ = cv2.projectPoints(pt3d, r_true, t_true, K, dist)
                proj_comp, _ = cv2.projectPoints(pt3d, r_comp, t_comp, K, dist)
                tx = vp_x + proj_true[0, 0, 0]
                ty = vp_y + (vp_h - 1 - proj_true[0, 0, 1])
                cx2 = vp_x + proj_comp[0, 0, 0]
                cy2 = vp_y + (vp_h - 1 - proj_comp[0, 0, 1])
                glColor3f(1.0, 0.85, 0.2)
                glBegin(GL_LINES)
                glVertex2f(tx, ty)
                glVertex2f(cx2, cy2)
                glEnd()
            else:
                glColor3f(1.0, 0.85, 0.2)
                glBegin(GL_LINE_LOOP)
                for a in range(0, 360, 30):
                    rad = np.radians(a)
                    glVertex2f(cx_pt + 4 * np.cos(rad), cy_pt + 4 * np.sin(rad))
                glEnd()

            glColor3f(0.2, 1.0, 0.3)
            glBegin(GL_LINE_LOOP)
            for a in range(0, 360, 30):
                rad = np.radians(a)
                glVertex2f(cx_pt + 5 * np.cos(rad), cy_pt + 5 * np.sin(rad))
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
