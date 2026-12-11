"""
Manages the dual split-screen layout.

  ┌─────────────────┬─────────────────┐
  │                 │                 │
  │   Global View   │   Camera View   │
  │  (orbit overview)│  (first person) │
  │                 │                 │
  └─────────────────┴─────────────────┘

Each frame:
  1. render_global() – full scene from an external orbit camera.
  2. render_camera() – scene from the user's 6-DOF camera.
  3. render_hud()    – 2D overlays (labels, status bar, mode indicator).

The diff overlay (toggle 'T') blends the true and computed camera renders.
"""

import math
import numpy as np
from OpenGL.GL import *
from OpenGL.GLU import *

from core.camera   import Camera
from picking.feature_matcher import remap_pt2d
from utils.gl_helpers import (
    setup_lighting, setup_lighting_alt, disable_lighting,
    set_perspective, set_ortho_2d,
    draw_world_axes, draw_ground_grid,
    draw_sky_gradient,
    draw_text_2d, draw_viewport_border,
    draw_hud_background, draw_hud_chip, text_width,
    draw_hud_circle_button, draw_crosshair_target_icon,
    BACKGROUND_COLOR,
    GLUT_BITMAP_HELVETICA_18,
    GLUT_BITMAP_HELVETICA_12,
)


class Renderer:
    """
    Owns the GL rendering for both viewports plus the 2D HUD.
    """

    # Global-view orbit parameters (distance computed per frame from scene bounds)
    MIN_ORBIT_DISTANCE = 34.0
    ORBIT_PADDING      = 1.08
    ORBIT_AZIMUTH      = 35.0   # degrees
    ORBIT_ELEVATION    = 40.0   # degrees

    FOV        = 60.0   # Camera View + picking
    GLOBAL_FOV = 65.0   # Global View only (slightly wider than Camera View)

    TOP_HUD_HEIGHT     = 74
    MIN_ZOOM_DISTANCE  = 3.0
    ZOOM_FACTOR        = 1.1
    DRONE_BTN_RADIUS   = 14
    DRONE_BTN_MARGIN   = 10

    def __init__(self, win_w: int, win_h: int):
        self.win_w = win_w
        self.win_h = win_h
        self._show_diff = False
        self._show_crosshair = False

        # Off-screen pixel buffers for the diff overlay
        self._buf_true     = None
        self._buf_computed = None

        # Persistent Global View orbit state
        self._orbit_center = np.zeros(3, dtype=np.float64)
        self._orbit_distance = self.MIN_ORBIT_DISTANCE
        self._orbit_azimuth = self.ORBIT_AZIMUTH
        self._orbit_elevation = self.ORBIT_ELEVATION
        self._orbit_user_locked = False
        self._orbit_max_distance = self.MIN_ORBIT_DISTANCE

        self._global_drone_mode = False
        self._drone_dolly_offset = 0.0
        self._drone_snap_pose: dict | None = None

        self._global_camera = self._default_orbit_camera()

    def on_resize(self, w: int, h: int):
        self.win_w = w
        self.win_h = h

    # viewport dimensions

    @property
    def global_viewport(self) -> tuple[int, int, int, int]:
        """(x, y, w, h) in GL convention (y from bottom)."""
        return (0, 0, self.win_w // 2, self.win_h)

    @property
    def camera_viewport(self) -> tuple[int, int, int, int]:
        half = self.win_w // 2
        return (half, 0, self.win_w - half, self.win_h)

    def toggle_diff(self):
        self._show_diff = not self._show_diff

    def set_diff(self, on: bool):
        self._show_diff = on

    @property
    def show_diff(self) -> bool:
        return self._show_diff

    def toggle_crosshair(self):
        self._show_crosshair = not self._show_crosshair

    # global orbit camera

    def _default_orbit_camera(self) -> Camera:
        """Fallback orbit camera before the first render_global update."""
        center = np.zeros(3, dtype=np.float64)
        return self._orbit_camera_at(center, self.MIN_ORBIT_DISTANCE)

    def _orbit_camera_at(self, center: np.ndarray, distance: float) -> Camera:
        az = math.radians(self._orbit_azimuth)
        el = math.radians(self._orbit_elevation)
        x = center[0] + distance * math.cos(el) * math.sin(az)
        y = center[1] + distance * math.sin(el)
        z = center[2] + distance * math.cos(el) * math.cos(az)
        cam = Camera(position=np.array([x, y, z], dtype=np.float64))
        cam._look_at = center.astype(np.float64).copy()
        cam._use_look_at = True
        return cam

    def _rebuild_global_camera(self):
        self._global_camera = self._orbit_camera_at(
            self._orbit_center, self._orbit_distance)

    def _compute_auto_fit(self, terrain, recorder, camera: Camera) -> tuple:
        """Return (center, distance, max_distance) for scene framing."""
        pts = self._collect_scene_points(terrain, recorder, camera)
        center = pts.mean(axis=0)
        radius = float(np.linalg.norm(pts - center, axis=1).max())
        half_fov = math.radians(self.GLOBAL_FOV / 2.0)
        sin_half = max(math.sin(half_fov), 1e-6)
        distance = max(
            self.MIN_ORBIT_DISTANCE,
            radius / sin_half * self.ORBIT_PADDING,
        )
        return center, distance, distance

    def _update_global_orbit(self, terrain, recorder, camera: Camera):
        """Auto-fit orbit when the user has not locked the view."""
        center, distance, max_dist = self._compute_auto_fit(
            terrain, recorder, camera)
        self._orbit_max_distance = max_dist
        if self._global_drone_mode:
            self._orbit_user_locked = True
            return
        if not self._orbit_user_locked:
            self._orbit_center = center
            self._orbit_distance = distance
            self._rebuild_global_camera()

    def reset_global_view(self, terrain, recorder, camera: Camera):
        """Restore auto-framed Global View (Home key)."""
        self.exit_global_drone_mode()
        self._orbit_user_locked = False
        center, distance, max_dist = self._compute_auto_fit(
            terrain, recorder, camera)
        self._orbit_center = center
        self._orbit_distance = distance
        self._orbit_max_distance = max_dist
        self._rebuild_global_camera()

    @staticmethod
    def _pose_changed(a: dict, b: dict,
                      pos_eps: float = 1e-4, quat_eps: float = 1e-3) -> bool:
        if np.linalg.norm(a["position"] - b["position"]) > pos_eps:
            return True
        dot = abs(float(np.dot(a["orientation"], b["orientation"])))
        return dot < 1.0 - quat_eps

    def enter_global_drone_mode(self, camera: Camera):
        """Snap Global View to the current drone angle."""
        self._global_drone_mode = True
        self._drone_dolly_offset = 0.0
        self._drone_snap_pose = camera.get_pose()
        self._orbit_user_locked = True
        self.sync_global_camera_from_drone(camera)

    def exit_global_drone_mode(self):
        """Return Global View to the fixed orbit camera."""
        if not self._global_drone_mode:
            return
        self._global_drone_mode = False
        self._drone_dolly_offset = 0.0
        self._drone_snap_pose = None
        self._rebuild_global_camera()

    def toggle_global_drone_mode(self, camera: Camera):
        """Toggle Global View between orbit overview and drone-angle snap."""
        if self._global_drone_mode:
            self.exit_global_drone_mode()
        else:
            self.enter_global_drone_mode(camera)

    def check_exit_drone_on_move(self, camera: Camera) -> bool:
        """Leave drone-angle mode when the true camera moves. Returns True if exited."""
        if not self._global_drone_mode or self._drone_snap_pose is None:
            return False
        if self._pose_changed(self._drone_snap_pose, camera.get_pose()):
            self.exit_global_drone_mode()
            return True
        return False

    @property
    def global_drone_mode(self) -> bool:
        return self._global_drone_mode

    def sync_global_camera_from_drone(self, camera: Camera):
        """Mirror the true camera into the Global View display camera."""
        cam = Camera(position=camera.position.copy())
        cam._orientation = camera._orientation.copy()
        cam._use_look_at = False
        if abs(self._drone_dolly_offset) > 1e-9:
            cam.position = cam.position + cam.forward * self._drone_dolly_offset
        self._global_camera = cam

    def _drone_button_layout(self) -> tuple[float, float, float]:
        """Return (center_x, center_y, radius) in GL screen pixels."""
        w, h = self.win_w, self.win_h
        r = self.DRONE_BTN_RADIUS
        cx = w // 2 - self.DRONE_BTN_MARGIN - r
        title_y = h - self.TOP_HUD_HEIGHT - 14
        cy = title_y + 9
        return cx, cy, r

    def hit_test_drone_button(self, gl_mx: int, gl_my: int) -> bool:
        """True if (gl_mx, gl_my) is inside the drone-angle HUD button."""
        cx, cy, r = self._drone_button_layout()
        dx = gl_mx - cx
        dy = gl_my - cy
        return dx * dx + dy * dy <= r * r

    def cursor_in_global_3d(self, gl_mx: int, gl_my: int) -> bool:
        """True if cursor is over Global View 3D area (below top HUD bar)."""
        gvx, gvy, gvw, gvh = self.global_viewport
        if not (gvx <= gl_mx < gvx + gvw and gvy <= gl_my < gvy + gvh):
            return False
        if gl_my > gvy + gvh - self.TOP_HUD_HEIGHT:
            return False
        return True

    def _global_ray_at_pixel(self, gl_mx: int, gl_my: int) -> tuple | None:
        """World-space ray through a Global View pixel (no GL, pure math)."""
        gvx, gvy, gvw, gvh = self.global_viewport
        local_x = gl_mx - gvx
        local_y = gl_my - gvy
        if not (0 <= local_x < gvw and 0 <= local_y < gvh):
            return None

        nx = (local_x / gvw) * 2.0 - 1.0
        ny = (local_y / gvh) * 2.0 - 1.0

        if self._global_drone_mode:
            cam_pos = self._global_camera.position
            forward = self._global_camera.forward
            right = self._global_camera.right
            up = self._global_camera.up
        else:
            self._rebuild_global_camera()
            cam_pos = self._global_camera.position
            center = self._orbit_center
            forward = center - cam_pos
            fn = float(np.linalg.norm(forward))
            if fn < 1e-9:
                return None
            forward /= fn

            world_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
            right = np.cross(forward, world_up)
            rn = float(np.linalg.norm(right))
            if rn < 1e-9:
                right = np.array([1.0, 0.0, 0.0], dtype=np.float64)
            else:
                right /= rn
            up = np.cross(right, forward)

        half_fov = math.radians(self.GLOBAL_FOV / 2.0)
        aspect = gvw / max(gvh, 1)
        tan_y = math.tan(half_fov)
        tan_x = tan_y * aspect

        ray_dir = forward + nx * tan_x * right + ny * tan_y * up
        dn = float(np.linalg.norm(ray_dir))
        if dn < 1e-9:
            return None
        ray_dir /= dn
        return cam_pos, ray_dir

    @staticmethod
    def _intersect_ray_plane_y(origin: np.ndarray, direction: np.ndarray,
                               plane_y: float) -> np.ndarray | None:
        if abs(direction[1]) < 1e-9:
            return None
        t = (plane_y - origin[1]) / direction[1]
        if t < 0:
            return None
        return origin + t * direction

    def zoom_global_at(self, gl_mx: int, gl_my: int, scroll_dy: float,
                       camera: Camera | None = None):
        """Scroll zoom toward the point under the cursor (fast plane ray)."""
        if not self.cursor_in_global_3d(gl_mx, gl_my):
            return
        if scroll_dy == 0:
            return

        if self._global_drone_mode:
            if camera is None:
                return
            self.sync_global_camera_from_drone(camera)

        ray = self._global_ray_at_pixel(gl_mx, gl_my)
        if ray is None:
            return
        origin, direction = ray
        hit = self._intersect_ray_plane_y(
            origin, direction, float(self._orbit_center[1]))
        if hit is None:
            return

        scale = self.ZOOM_FACTOR ** (-scroll_dy)

        if self._global_drone_mode:
            if camera is None:
                return
            display_pos = self._global_camera.position.copy()
            frac = 1.0 - scale
            new_display = display_pos + frac * (hit - display_pos)
            base_pos = camera.position.astype(np.float64)
            fwd = self._global_camera.forward
            new_offset = float(np.dot(new_display - base_pos, fwd))
            max_dolly = self._orbit_max_distance
            new_offset = max(-max_dolly, min(max_dolly, new_offset))
            if abs(new_offset - self._drone_dolly_offset) < 1e-6:
                return
            self._drone_dolly_offset = new_offset
            self._orbit_user_locked = True
            self.sync_global_camera_from_drone(camera)
            return

        old_dist = self._orbit_distance
        new_dist = max(
            self.MIN_ZOOM_DISTANCE,
            min(self._orbit_max_distance, old_dist * scale),
        )
        if abs(new_dist - old_dist) < 1e-6:
            return

        frac = 1.0 - new_dist / old_dist
        self._orbit_center = (
            self._orbit_center + frac * (hit - self._orbit_center))
        self._orbit_distance = new_dist
        self._orbit_user_locked = True
        self._rebuild_global_camera()

    @staticmethod
    def _collect_scene_points(terrain, recorder, camera: Camera) -> np.ndarray:
        """Points used to frame the Global View orbit."""
        mn, mx = terrain.bbox()
        corners = np.array([
            [mn[0], mn[1], mn[2]], [mx[0], mn[1], mn[2]],
            [mn[0], mx[1], mn[2]], [mx[0], mx[1], mn[2]],
            [mn[0], mn[1], mx[2]], [mx[0], mn[1], mx[2]],
            [mn[0], mx[1], mx[2]], [mx[0], mx[1], mx[2]],
        ], dtype=np.float64)

        extras: list[np.ndarray] = [camera.position.astype(np.float64)]
        for pose in recorder.poses:
            extras.append(pose["position"].astype(np.float64))
        for pose in recorder.tracker_true_poses:
            extras.append(pose["position"].astype(np.float64))
        for pose in recorder.tracker_computed_poses:
            extras.append(pose["position"].astype(np.float64))
        for pose in recorder.feature_true_poses:
            extras.append(pose["position"].astype(np.float64))
        for pose in recorder.feature_computed_poses:
            extras.append(pose["position"].astype(np.float64))

        return np.vstack([corners, np.array(extras, dtype=np.float64)])

    def apply_global_camera(self):
        """Load the orbit camera into GL_MODELVIEW."""
        self._apply_global_camera()

    def _apply_global_camera(self):
        cam = self._global_camera
        if getattr(cam, '_use_look_at', False):
            glLoadIdentity()
            pos = cam.position
            gluLookAt(pos[0], pos[1], pos[2],
                      cam._look_at[0], cam._look_at[1], cam._look_at[2],
                      0, 1, 0)
        else:
            cam.apply()

    # main render entry points

    @staticmethod
    def _should_draw_trackers(state_info: dict) -> bool:
        """Whether to draw 3D pick pillars (mirrors 2D marker visibility rules)."""
        if state_info.get("feature_phase_id") == "RUN":
            return False
        if state_info.get("mode") in ("PICK", "PLAYBACK"):
            return True
        if state_info.get("mode") != "TRACKERS":
            return False
        return state_info.get("show_tracker_markers", False)

    def render_global(self, terrain, camera: Camera,
                      recorder, picker, state_info: dict,
                      sphere_trackers=None):
        """Render the Global View (left viewport)."""
        self._update_global_orbit(terrain, recorder, camera)
        if self._global_drone_mode:
            self.sync_global_camera_from_drone(camera)

        x, y, w, h = self.global_viewport
        glViewport(x, y, w, h)
        glScissor( x, y, w, h)
        glEnable(GL_SCISSOR_TEST)

        # Sky gradient background
        draw_sky_gradient(w, h)

        # Projection (wider FOV than Camera View for overview)
        set_perspective(self.GLOBAL_FOV, w, h)

        # Modelview
        glMatrixMode(GL_MODELVIEW)
        self._apply_global_camera()

        setup_lighting()

        # Terrain
        terrain.draw()

        if sphere_trackers is not None:
            sphere_trackers.draw()

        disable_lighting()

        # Scene decorations
        draw_world_axes(3.0)
        draw_ground_grid(size=20.0, y=terrain.bbox()[0][1] - 0.1)

        # Recorded path
        recorder.draw_path()
        if state_info.get("mode") == "TRACKERS":
            recorder.draw_tracker_paths()
        recorder.draw_feature_paths()

        # Pick trackers (not shown in Feature RUN — PRE landmarks differ from matches)
        if self._should_draw_trackers(state_info):
            picker.draw_trackers(terrain.bbox()[0][1])

        # True camera glyph (green)
        picker.draw_camera_glyph(camera, (0.1, 1.0, 0.1), "TRUE")

        # Computed camera glyph (orange)
        if picker.computed_camera is not None:
            if (state_info.get("mode") == "TRACKERS"
                    or state_info.get("feature_phase_id") == "RUN"):
                picker.draw_camera_glyph(picker.computed_camera,
                                         (1.0, 0.4, 0.1), "COMPUTED")

        self._render_global_legend(x, y, w, h, recorder, state_info)

        glDisable(GL_SCISSOR_TEST)

    def _render_global_legend(self, vp_x: int, vp_y: int, vp_w: int, vp_h: int,
                                recorder, state_info: dict):
        """Draw TRUE / COMPUTED legend when tracker paths are present."""
        show_tracker = (state_info.get("mode") == "TRACKERS"
                        and recorder.tracker_true_poses)
        show_feature = (recorder.feature_true_poses
                        and not recorder.tracker_true_poses)
        if not show_tracker and not show_feature:
            return

        glDisable(GL_DEPTH_TEST)
        glDisable(GL_LIGHTING)
        set_ortho_2d(self.win_w, self.win_h)

        lx = vp_x + 12
        ly = vp_y + vp_h - self.TOP_HUD_HEIGHT - 56
        if show_tracker:
            self._label("TRUE path / camera", lx, ly,
                        (0.15, 0.85, 0.2), font=GLUT_BITMAP_HELVETICA_12)
            self._label("COMPUTED path / camera", lx, ly - 16,
                        (1.0, 0.45, 0.1), font=GLUT_BITMAP_HELVETICA_12)
        if show_feature:
            self._label("Feature matching paths", lx, ly - 32,
                        (0.7, 0.85, 1.0), font=GLUT_BITMAP_HELVETICA_12)

        glEnable(GL_DEPTH_TEST)

    def render_camera_view(self, terrain, camera: Camera,
                           picker, state_info: dict,
                           sphere_trackers=None):
        """Render the Camera (first-person) View (right viewport)."""
        x, y, w, h = self.camera_viewport
        glViewport(x, y, w, h)
        glScissor( x, y, w, h)
        glEnable(GL_SCISSOR_TEST)

        draw_sky_gradient(w, h)
        set_perspective(self.FOV, w, h)

        glMatrixMode(GL_MODELVIEW)
        camera.apply()

        use_alt = state_info.get("feature_run_lighting", False)
        if use_alt:
            setup_lighting_alt()
        else:
            setup_lighting()
        terrain.draw()
        if sphere_trackers is not None:
            sphere_trackers.draw()
        disable_lighting()

        if self._should_draw_trackers(state_info):
            picker.draw_trackers(terrain.bbox()[0][1])

        glDisable(GL_SCISSOR_TEST)

        # Optionally overlay diff
        if self._show_diff and picker.computed_camera is not None:
            self._render_diff_overlay(terrain, camera, picker, x, y, w, h,
                                      use_alt_lighting=use_alt)

        # Feature keypoint overlay (PRE phase)
        ref_kps = state_info.get("feature_keypoints")
        if ref_kps:
            ref_vp = state_info.get("feature_keypoint_viewport")
            self.draw_feature_keypoints(ref_kps, x, y, w, h, ref_viewport=ref_vp)

        # 2D pick markers and center reticle overlay
        show_markers = self._should_draw_trackers(state_info)
        picker.draw_2d_markers(
            self.win_w, self.win_h, x, y, w, h, show=show_markers)
        if self._show_crosshair:
            self._render_camera_crosshair(x, y, w, h)

    def grab_camera_view(
        self,
        terrain,
        camera: Camera,
        vp_x: int,
        vp_y: int,
        vp_w: int,
        vp_h: int,
        *,
        sphere_trackers=None,
        use_alt_lighting: bool = False,
    ) -> np.ndarray:
        """
        Render the Camera View off-screen and return RGB image (H, W, 3)
        with row 0 = top (OpenCV image convention).
        """
        glViewport(vp_x, vp_y, vp_w, vp_h)
        # Scissor so the clear cannot wipe the other viewport, and a fixed
        # background so SIFT sees the same image whatever ran before.
        glScissor(vp_x, vp_y, vp_w, vp_h)
        glEnable(GL_SCISSOR_TEST)
        glClearColor(*BACKGROUND_COLOR)
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        glDisable(GL_SCISSOR_TEST)
        set_perspective(self.FOV, vp_w, vp_h)
        glMatrixMode(GL_MODELVIEW)
        camera.apply()
        if use_alt_lighting:
            setup_lighting_alt()
        else:
            setup_lighting()
        terrain.draw()
        if sphere_trackers is not None:
            sphere_trackers.draw()
        disable_lighting()
        buf = glReadPixels(vp_x, vp_y, vp_w, vp_h,
                           GL_RGB, GL_UNSIGNED_BYTE)
        rgb = np.frombuffer(buf, dtype=np.uint8).reshape(vp_h, vp_w, 3)
        return np.flipud(rgb.copy())

    def draw_feature_keypoints(self, keypoints, vp_x, vp_y, vp_w, vp_h,
                               *, ref_viewport=None):
        """Draw small circles at ORB keypoints in the Camera View."""
        if not keypoints or vp_w <= 0 or vp_h <= 0:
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
        glPointSize(4.0)
        glColor3f(0.2, 0.85, 1.0)
        glBegin(GL_POINTS)
        for kp in keypoints:
            x, y = remap_pt2d(kp.pt, ref_viewport or (0, 0), (vp_w, vp_h))
            glVertex2f(x, vp_h - 1 - y)
        glEnd()
        glPointSize(1.0)

        glPopMatrix()
        glMatrixMode(GL_PROJECTION)
        glPopMatrix()
        glMatrixMode(GL_MODELVIEW)

    # diff overlay

    def _render_diff_overlay(self, terrain, true_cam: Camera,
                              picker, vp_x, vp_y, vp_w, vp_h,
                              *, use_alt_lighting: bool = False):
        """
        Render both true and computed camera views into pixel buffers,
        then show their absolute difference as a semi-transparent overlay.
        """
        buf_true = self.grab_camera_view(
            terrain, true_cam, vp_x, vp_y, vp_w, vp_h,
            use_alt_lighting=use_alt_lighting)
        buf_computed = self.grab_camera_view(
            terrain, picker.computed_camera, vp_x, vp_y, vp_w, vp_h,
            use_alt_lighting=use_alt_lighting)

        diff = np.abs(buf_true.astype(np.int16) -
                      buf_computed.astype(np.int16)).astype(np.uint8)
        # Amplify
        diff = np.clip(diff * 3, 0, 255).astype(np.uint8)

        # grab_camera_view returns row 0 = top (OpenCV convention), but GL
        # textures expect row 0 = bottom, so flip back before upload.
        diff = np.flipud(diff).copy()

        # Draw diff as texture overlay
        tex = glGenTextures(1)
        glBindTexture(GL_TEXTURE_2D, tex)
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB, vp_w, vp_h, 0,
                     GL_RGB, GL_UNSIGNED_BYTE, diff)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)

        glViewport(vp_x, vp_y, vp_w, vp_h)
        glMatrixMode(GL_PROJECTION)
        glPushMatrix()
        glLoadIdentity()
        gluOrtho2D(0, 1, 0, 1)
        glMatrixMode(GL_MODELVIEW)
        glPushMatrix()
        glLoadIdentity()

        glEnable(GL_TEXTURE_2D)
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        glColor4f(1, 1, 1, 0.6)
        glBegin(GL_QUADS)
        glTexCoord2f(0,0); glVertex2f(0,0)
        glTexCoord2f(1,0); glVertex2f(1,0)
        glTexCoord2f(1,1); glVertex2f(1,1)
        glTexCoord2f(0,1); glVertex2f(0,1)
        glEnd()
        glDisable(GL_BLEND)
        glDisable(GL_TEXTURE_2D)

        glPopMatrix()
        glMatrixMode(GL_PROJECTION)
        glPopMatrix()
        glMatrixMode(GL_MODELVIEW)

        glDeleteTextures([tex])

    def _render_camera_crosshair(self, vp_x: int, vp_y: int, vp_w: int, vp_h: int):
        """Draw a red plus at the center of the camera viewport."""
        cx = vp_x + vp_w * 0.5
        cy = vp_y + vp_h * 0.5
        half_len = 8.0

        glViewport(0, 0, self.win_w, self.win_h)
        glMatrixMode(GL_PROJECTION)
        glPushMatrix()
        glLoadIdentity()
        gluOrtho2D(0, self.win_w, 0, self.win_h)
        glMatrixMode(GL_MODELVIEW)
        glPushMatrix()
        glLoadIdentity()

        glDisable(GL_DEPTH_TEST)
        glDisable(GL_LIGHTING)
        glColor3f(1.0, 0.1, 0.1)
        glLineWidth(2.0)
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

    # HUD

    _GLOBAL_VIEW_SEGMENTS = (
        ("Scroll zoom", None),
        ("Home reset view", None),
        ("O crosshair", "crosshair"),
    )
    _NAV_HINTS_BASE = (
        "WASD move  arrows yaw/pitch  PgUp/PgDn up/down"
    )
    _MODE_HINTS = {
        "record": ("Recording",
                   "WASD move  arrows yaw/pitch  PgUp/PgDn up/down  "
                   "B bookmark  Ctrl+R playback"),
        "playback": ("Playback",
                     "←/→ step  PgUp/PgDn step  P pick  r → Record"),
        "playback/picking": ("Playback pick",
                             "click 2D  click 3D  C compute  X clear  "
                             "T diff  P back to playback"),
        "picking": ("Pick",
                    "click 2D  click 3D  C compute  X clear  T diff  P off"),
        "trackers": ("Trackers",
                     "WASD move  B capture  C compute  N/M step  T diff  I off"),
        "feature/pre": ("Feature",
                        "V ref view  Enter → run  P map landmark  F off"),
        "feature/pre_pick": ("Feature pick",
                             "click 2D  click 3D  N/M view  P done  F off"),
        "feature/run": ("Feature",
                        "B capture  N/M step  T diff  F off"),
    }
    _GLOBAL_SEGMENTS = (
        ("I trackers", "trackers"),
        ("F feature", "feature"),
        ("P picking", "pick"),
        ("R recording", "record"),
    )

    def _active_hud_group(self, state_info: dict) -> str:
        chart = state_info.get("chart_state")
        if chart:
            if chart == "navigation":
                return "navigate"
            return chart

        mode = state_info.get("mode", "NAVIGATE")
        rec = state_info.get("record_state", "IDLE")
        feat_id = state_info.get("feature_phase_id", "OFF")

        if mode == "PICK" and rec == "PLAYBACK":
            return "playback/picking"
        if mode == "PICK":
            return "picking"
        if mode == "TRACKERS":
            return "trackers"
        if feat_id == "PRE":
            if mode == "PICK":
                return "feature/pre_pick"
            return "feature/pre"
        if feat_id == "RUN":
            return "feature/run"
        if rec == "PLAYBACK":
            return "playback"
        if rec == "RECORDING":
            return "record"
        return "navigate"

    def _navigate_hints(self, state_info: dict) -> str:
        return self._NAV_HINTS_BASE

    def _global_segment_active(self, seg_id: str, state_info: dict) -> bool:
        chart = state_info.get("chart_state")
        if seg_id == "crosshair":
            return self._show_crosshair
        if seg_id == "trackers":
            return chart == "trackers" if chart else (
                state_info.get("mode") == "TRACKERS")
        if seg_id == "feature":
            if chart:
                return chart in ("feature/pre", "feature/pre_pick", "feature/run")
            return state_info.get("feature_phase_id") in ("PRE", "RUN")
        if seg_id == "pick":
            if chart:
                return chart in ("picking", "playback/picking", "feature/pre_pick")
            return state_info.get("mode") == "PICK"
        if seg_id == "record":
            if chart:
                return chart in ("record", "playback", "playback/picking")
            return state_info.get("record_state") in ("RECORDING", "PLAYBACK")
        return False

    def _draw_hints_chip(self, x: int, y: int, chip_w: int, chip_h: int,
                         label: str, hints: str, is_active: bool, pad: int,
                         font_label, font_keys):
        chip_alpha = 0.35 if is_active else 0.12
        label_color = (0.95, 0.95, 0.5) if is_active else (0.55, 0.55, 0.45)
        hint_color = (0.75, 0.88, 0.75) if is_active else (0.45, 0.55, 0.45)
        label_text = f"{label}:"
        label_w = text_width(label_text, font_label)
        draw_hud_chip(x, y, chip_w, chip_h, chip_alpha)
        self._label(label_text, x + pad, y + 4, label_color, font_label)
        self._label(hints, x + pad + label_w + pad, y + 4,
                    hint_color, font_keys)

    def _draw_global_bindings_row(self, state_info: dict, x: int, y: int,
                                  panel_w: int, chip_h: int, pad: int,
                                  font_keys):
        chip_w = panel_w - 12
        draw_hud_chip(x, y, chip_w, chip_h, 0.12)
        seg_x = x + pad
        active_color = (0.75, 0.88, 0.75)
        idle_color = (0.45, 0.55, 0.45)
        for i, (text, seg_id) in enumerate(self._GLOBAL_SEGMENTS):
            if i > 0:
                self._label("  ", seg_x, y + 4, idle_color, font_keys)
                seg_x += text_width("  ", font_keys)
            color = active_color if self._global_segment_active(
                seg_id, state_info) else idle_color
            self._label(text, seg_x, y + 4, color, font_keys)
            seg_x += text_width(text, font_keys)
        esc_x = panel_w - text_width("ESC quit", font_keys) - 8
        self._label("ESC quit", esc_x, y + 4, (0.5, 0.5, 0.5), font_keys)

    def _draw_global_view_row(self, state_info: dict, x: int, y: int,
                              panel_w: int, chip_h: int, pad: int,
                              font_keys):
        chip_w = panel_w - 12
        draw_hud_chip(x, y, chip_w, chip_h, 0.12)
        seg_x = x + pad
        hint_color = (0.75, 0.88, 0.75)
        idle_color = (0.45, 0.55, 0.45)
        for i, (text, seg_id) in enumerate(self._GLOBAL_VIEW_SEGMENTS):
            if i > 0:
                self._label("  ", seg_x, y + 4, idle_color, font_keys)
                seg_x += text_width("  ", font_keys)
            if seg_id is None:
                color = hint_color
            else:
                color = hint_color if self._global_segment_active(
                    seg_id, state_info) else idle_color
            self._label(text, seg_x, y + 4, color, font_keys)
            seg_x += text_width(text, font_keys)

    def _draw_mode_bindings_row(self, state_info: dict, x: int, y: int,
                                panel_w: int, chip_h: int, pad: int,
                                font_label, font_keys):
        active = self._active_hud_group(state_info)
        if active == "navigate":
            label, hints = "Navigate", self._navigate_hints(state_info)
        else:
            label, hints = self._MODE_HINTS[active]
        chip_w = panel_w - 12
        self._draw_hints_chip(x, y, chip_w, chip_h, label, hints,
                              is_active=True, pad=pad,
                              font_label=font_label, font_keys=font_keys)

    def _draw_key_groups(self, state_info: dict, w: int, h: int):
        panel_w = w // 2
        x = 6
        y = h - self.TOP_HUD_HEIGHT + 6
        chip_h = 18
        chip_gap = 4
        pad = 4
        font_label = GLUT_BITMAP_HELVETICA_12
        font_keys = GLUT_BITMAP_HELVETICA_12

        self._draw_global_bindings_row(state_info, x, y, panel_w, chip_h,
                                       pad, font_keys)
        y += chip_h + chip_gap
        self._draw_global_view_row(state_info, x, y, panel_w, chip_h, pad,
                                   font_keys)
        y += chip_h + chip_gap
        self._draw_mode_bindings_row(state_info, x, y, panel_w, chip_h, pad,
                                     font_label, font_keys)

    def render_hud(self, state_info: dict):
        """Render 2D text overlays over the full window."""
        w, h = self.win_w, self.win_h
        glViewport(0, 0, w, h)
        glDisable(GL_DEPTH_TEST)
        glDisable(GL_LIGHTING)

        set_ortho_2d(w, h)

        # Top HUD bar (left / Global View panel only)
        draw_hud_background(0, h - self.TOP_HUD_HEIGHT, w // 2,
                            self.TOP_HUD_HEIGHT, 0.55)

        # Viewport titles (row 1, centered in each half)
        title_font = GLUT_BITMAP_HELVETICA_18
        gv_title = "GLOBAL VIEW"
        cv_title = "CAMERA VIEW"
        gv_w = text_width(gv_title, title_font)
        cv_w = text_width(cv_title, title_font)
        title_y = h - self.TOP_HUD_HEIGHT - 14
        self._label(gv_title, w // 4 - gv_w // 2, title_y,
                    (0.9, 0.9, 0.5), title_font)
        self._label(cv_title, w // 2 + w // 4 - cv_w // 2, title_y,
                    (0.9, 0.9, 0.5), title_font)

        self._draw_key_groups(state_info, w, h)

        btn_cx, btn_cy, btn_r = self._drone_button_layout()
        draw_hud_circle_button(btn_cx, btn_cy, btn_r,
                             active=self._global_drone_mode)
        draw_crosshair_target_icon(btn_cx, btn_cy, btn_r)

        # Centre divider
        glColor3f(0.5, 0.5, 0.5)
        glLineWidth(1.5)
        glBegin(GL_LINES)
        glVertex2i(w // 2, 0)
        glVertex2i(w // 2, h)
        glEnd()
        glLineWidth(1.0)

        # status bar
        mode       = state_info.get("mode",   "NAVIGATE")
        picks      = state_info.get("picks",  0)
        pending_2d = state_info.get("pending_2d", False)
        rec        = state_info.get("record_state", "IDLE")
        pos        = state_info.get("cam_pos", np.zeros(3))
        playback   = state_info.get("playback_pose")
        tracker    = state_info.get("tracker_step")
        feature    = state_info.get("feature_step")
        feat_view  = state_info.get("feature_view_step")
        feat_phase = state_info.get("feature_phase")

        draw_hud_background(0, 0, w, 22, 0.55)

        status = (f"  Mode: {mode}  |  "
                  f"Recorder: {rec}  |  "
                  f"Picks: {picks}/4+  |  "
                  f"Pos: ({pos[0]:.2f}, {pos[1]:.2f}, {pos[2]:.2f})")
        if feat_phase:
            status += f"  |  {feat_phase}"
        if playback:
            status += f"  |  Pose: {playback}"
        if tracker:
            status += f"  |  Tracker: {tracker}"
        if feat_view:
            status += f"  |  View: {feat_view}"
        if feature:
            status += f"  |  Feature: {feature}"
        if pending_2d:
            status += "  |  Pending: click Global View for 3D"
        if self._show_diff:
            status += "  |  [DIFF ON — press T to move]"

        self._label(status, 6, 6, (0.85, 0.85, 0.85),
                    font=GLUT_BITMAP_HELVETICA_12)

        toast = state_info.get("toast_message")
        if toast:
            self._render_toast(toast, w, h)

        glEnable(GL_DEPTH_TEST)

    def _wrap_text(self, text: str, max_width: int, font) -> list[str]:
        """Break text into lines that fit within max_width pixels."""
        words = text.split()
        if not words:
            return [""]
        lines: list[str] = []
        current = ""
        for word in words:
            candidate = f"{current} {word}".strip() if current else word
            if text_width(candidate, font) <= max_width:
                current = candidate
            else:
                if current:
                    lines.append(current)
                current = word
        if current:
            lines.append(current)
        return lines

    def _toast_layout(self, message: str, w: int, h: int) -> tuple[int, int, int, int]:
        """Return toast box (x, y, width, height) in GL screen pixels."""
        font = GLUT_BITMAP_HELVETICA_12
        pad = 12
        line_h = 16
        max_text_w = int(w * 0.7) - 2 * pad

        lines = self._wrap_text(message, max_text_w, font)
        text_w = max(text_width(line, font) for line in lines)
        box_w = text_w + 2 * pad
        box_h = len(lines) * line_h + 2 * pad
        box_x = (w - box_w) // 2
        box_y = (h - box_h) // 2
        return box_x, box_y, box_w, box_h

    def hit_test_toast(self, gl_mx: int, gl_my: int,
                       message: str, w: int, h: int) -> bool:
        """True if (gl_mx, gl_my) is inside the center-screen toast."""
        box_x, box_y, box_w, box_h = self._toast_layout(message, w, h)
        return (box_x <= gl_mx < box_x + box_w
                and box_y <= gl_my < box_y + box_h)

    def _render_toast(self, message: str, w: int, h: int):
        """Center-screen popup for transient user feedback."""
        font = GLUT_BITMAP_HELVETICA_12
        pad = 12
        line_h = 16

        box_x, box_y, box_w, box_h = self._toast_layout(message, w, h)
        max_text_w = int(w * 0.7) - 2 * pad
        lines = self._wrap_text(message, max_text_w, font)

        draw_hud_background(box_x, box_y, box_w, box_h, alpha=0.8)

        text_x = box_x + pad
        text_y = box_y + pad + (len(lines) - 1) * line_h
        for line in lines:
            self._label(line, text_x, text_y, (1.0, 1.0, 1.0), font)
            text_y -= line_h

    @staticmethod
    def _label(text: str, x: int, y: int,
               color=(1,1,1), font=None):
        if font is None:
            font = GLUT_BITMAP_HELVETICA_18
        draw_text_2d(x, y, text, color, font)
