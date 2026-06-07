"""
Manages the dual split-screen layout.

  ┌─────────────────┬─────────────────┐
  │                 │                 │
  │   Global View   │   Camera View   │
  │  (fixed orbit)  │  (first person) │
  │                 │                 │
  └─────────────────┴─────────────────┘

Each frame:
  1. render_global() – full scene from an external orbit camera.
  2. render_camera() – scene from the user's 6-DOF camera.
  3. render_hud()    – 2D overlays (labels, status bar, mode indicator).

The diff overlay (toggle 'T') blends the true and computed camera renders.
"""

import numpy as np
from OpenGL.GL import *
from OpenGL.GLU import *

from core.camera   import Camera
from utils.gl_helpers import (
    setup_lighting, disable_lighting,
    set_perspective, set_ortho_2d,
    draw_world_axes, draw_ground_grid,
    draw_sky_gradient,
    draw_text_2d, draw_viewport_border,
    draw_hud_background,
    GLUT_BITMAP_HELVETICA_18,
    GLUT_BITMAP_HELVETICA_12,
    enable_high_quality,
)


class Renderer:
    """
    Owns the GL rendering for both viewports plus the 2D HUD.
    """

    # Fixed global-view orbit parameters
    ORBIT_DISTANCE = 30.0  # default, will be overridden to fit terrain
    ORBIT_AZIMUTH  = 0.0   # top-down view
    ORBIT_ELEVATION = 85.0   # near top-down view
    # Multiplier to scale orbit distance when fitting terrain (tighter zoom)
    FIT_MULTIPLIER = 0.5

    FOV = 60.0

    def __init__(self, win_w: int, win_h: int):
        self.win_w = win_w
        self.win_h = win_h
        self._show_diff = False
        self._show_crosshair = True

        # Off-screen pixel buffers for the diff overlay
        self._buf_true     = None
        self._buf_computed = None

        # Precalculate orbit camera position
        self._global_camera = self._make_orbit_camera()

    def on_resize(self, w: int, h: int):
        self.win_w = w
        self.win_h = h
        # Recreate orbit camera; distance will be set later when terrain is known
        self._global_camera = self._make_orbit_camera()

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

    def toggle_crosshair(self):
        self._show_crosshair = not self._show_crosshair

    # global orbit camera

    def _make_orbit_camera(self) -> Camera:
        """Create an orbit camera with default parameters.
        The distance will be adjusted later to fit the terrain.
        """
        import math
        az  = math.radians(self.ORBIT_AZIMUTH)
        el  = math.radians(self.ORBIT_ELEVATION)
        d   = self.ORBIT_DISTANCE
        x   = d * math.cos(el) * math.sin(az)
        y   = d * math.sin(el)
        z   = d * math.cos(el) * math.cos(az)
        cam = Camera(position=np.array([x, y, z]))
        # Look at origin
        cam._look_at = np.zeros(3)
        cam._use_look_at = True
        return cam
    
    def _fit_orbit_to_terrain(self, terrain):
        """Adjust the orbit camera distance so the entire terrain fits in view.
        Computes a suitable distance based on the terrain's bounding box diagonal.
        """
        # Get terrain bounds: ((min_x, min_y, min_z), (max_x, max_y, max_z))
        bbox_min, bbox_max = terrain.bbox()
        # Compute size extents
        extents = np.array(bbox_max) - np.array(bbox_min)
        # Approximate needed distance as 1.5 * diagonal length
        diag = np.linalg.norm(extents)
        new_dist = diag * 1.5
        # Update orbit parameters using a tighter fit multiplier
        self.ORBIT_DISTANCE = new_dist * self.FIT_MULTIPLIER
        # Recreate orbit camera with new distance
        self._global_camera = self._make_orbit_camera()


    def apply_global_camera(self):
        """Load the fixed orbit camera into GL_MODELVIEW."""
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

    def render_global(self, terrain, camera: Camera,
                      recorder, picker, state_info: dict):
        """Render the Global View (left viewport). Adjust camera to fit terrain."""
        # Ensure the orbit camera fits the terrain bounds
        self._fit_orbit_to_terrain(terrain)
        x, y, w, h = self.global_viewport
        glViewport(x, y, w, h)
        glScissor( x, y, w, h)
        glEnable(GL_SCISSOR_TEST)
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        enable_high_quality()

        # Sky gradient background
        draw_sky_gradient(w, h)

        # Projection
        set_perspective(self.FOV, w, h)

        # Modelview
        glMatrixMode(GL_MODELVIEW)
        self._apply_global_camera()

        setup_lighting()

        # Terrain
        terrain.draw()

        disable_lighting()

        # Scene decorations
        draw_world_axes(3.0)
        draw_ground_grid(size=20.0, y=terrain.bbox()[0][1] - 0.1)

        # Recorded path
        recorder.draw_path()

        # Pick trackers
        picker.draw_trackers(terrain.bbox()[0][1])

        # True camera glyph (green)
        picker.draw_camera_glyph(camera, (0.1, 1.0, 0.1), "TRUE")

        # Computed camera glyph (red/orange)
        if picker.computed_camera is not None:
            picker.draw_camera_glyph(picker.computed_camera,
                                     (1.0, 0.4, 0.1), "COMPUTED")

        glDisable(GL_SCISSOR_TEST)

    def render_camera_view(self, terrain, camera: Camera,
                           picker, state_info: dict):
        """Render the Camera (first-person) View (right viewport)."""
        x, y, w, h = self.camera_viewport
        glViewport(x, y, w, h)
        glScissor( x, y, w, h)
        glEnable(GL_SCISSOR_TEST)

        draw_sky_gradient(w, h)
        set_perspective(self.FOV, w, h)

        glMatrixMode(GL_MODELVIEW)
        camera.apply()

        setup_lighting()
        terrain.draw()
        disable_lighting()

        picker.draw_trackers(terrain.bbox()[0][1])

        glDisable(GL_SCISSOR_TEST)

        # Optionally overlay diff
        if self._show_diff and picker.computed_camera is not None:
            self._render_diff_overlay(terrain, camera, picker, x, y, w, h)

        # 2D pick markers and center reticle overlay
        picker.draw_2d_markers(self.win_w, self.win_h, x, y, w, h)
        if self._show_crosshair:
            self._render_camera_crosshair(x, y, w, h)

    # diff overlay

    def _render_diff_overlay(self, terrain, true_cam: Camera,
                              picker, vp_x, vp_y, vp_w, vp_h):
        """
        Render both true and computed camera views into pixel buffers,
        then show their absolute difference as a semi-transparent overlay.
        """
        def _grab_view(cam: Camera) -> np.ndarray:
            glViewport(vp_x, vp_y, vp_w, vp_h)
            glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
            set_perspective(self.FOV, vp_w, vp_h)
            glMatrixMode(GL_MODELVIEW)
            cam.apply()
            setup_lighting()
            terrain.draw()
            disable_lighting()
            buf = glReadPixels(vp_x, vp_y, vp_w, vp_h,
                               GL_RGB, GL_UNSIGNED_BYTE)
            return np.frombuffer(buf, dtype=np.uint8).reshape(vp_h, vp_w, 3)

        buf_true     = _grab_view(true_cam)
        buf_computed = _grab_view(picker.computed_camera)

        diff = np.abs(buf_true.astype(np.int16) -
                      buf_computed.astype(np.int16)).astype(np.uint8)
        # Amplify
        diff = np.clip(diff * 3, 0, 255).astype(np.uint8)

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

    def render_hud(self, state_info: dict):
        """Render 2D text overlays over the full window."""
        w, h = self.win_w, self.win_h
        glViewport(0, 0, w, h)
        glDisable(GL_DEPTH_TEST)
        glDisable(GL_LIGHTING)

        set_ortho_2d(w, h)

        # viewport labels
        self._label("GLOBAL VIEW",  20, h - 22, (0.9, 0.9, 0.5))
        self._label("CAMERA VIEW", w//2 + 20, h - 22, (0.9, 0.9, 0.5))

        # Centre divider
        glColor3f(0.5, 0.5, 0.5)
        glLineWidth(1.5)
        glBegin(GL_LINES)
        glVertex2i(w//2, 0)
        glVertex2i(w//2, h)
        glEnd()
        glLineWidth(1.0)

        # status bar
        mode       = state_info.get("mode",   "NAVIGATE")
        picks      = state_info.get("picks",  0)
        pending_2d = state_info.get("pending_2d", False)
        rec        = state_info.get("record_state", "IDLE")
        pos        = state_info.get("cam_pos", np.zeros(3))
        playback   = state_info.get("playback_pose")

        draw_hud_background(0, 0, w, 22, 0.55)

        status = (f"  Mode: {mode}  |  "
                  f"Recorder: {rec}  |  "
                  f"Picks: {picks}/4+  |  "
                  f"Pos: ({pos[0]:.2f}, {pos[1]:.2f}, {pos[2]:.2f})")
        if playback:
            status += f"  |  Pose: {playback}"
        if pending_2d:
            status += "  |  Pending: click Global View for 3D"
        if self._show_diff:
            status += "  |  [DIFF ON]"

        self._label(status, 6, 6, (0.85, 0.85, 0.85),
                    font=GLUT_BITMAP_HELVETICA_12)

        # keybind reminder
        keys = ("Arrows: move/rotate  |  </> : up/down  |  "
                "R: record  B: bookmark  O: crosshair  Ctrl+R: playback  "
                "P: manual pick (2D then 3D)  C: compute pose  T: diff  ESC: quit")
        self._label(keys, 6, h - 42, (0.6, 0.8, 0.6),
                    font=GLUT_BITMAP_HELVETICA_12)

        glEnable(GL_DEPTH_TEST)

    @staticmethod
    def _label(text: str, x: int, y: int,
               color=(1,1,1), font=None):
        if font is None:
            font = GLUT_BITMAP_HELVETICA_18
        draw_text_2d(x, y, text, color, font)
