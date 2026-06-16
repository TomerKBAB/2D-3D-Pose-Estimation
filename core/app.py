"""
Top-level application controller.

  • Owns the Camera, Terrain, Recorder, Picker, and Renderer.
  • Routes GLFW keyboard / mouse events to the appropriate subsystem.
  • Drives the update / render loop.

Application Modes
-----------------
  NAVIGATE  – default; WASD/arrows/page keys move the camera; R/B record poses.
  PLAYBACK  – Ctrl+R; Left/Right or Page Up/Down step recorded poses.
  PICK      – P; manual 2D (Camera View) then 3D (Global View); C runs solvePnP.
  FEATURE   – F; Mode D ORB feature matching (ENTER ref views, V run, B capture).

Trackers (recorder IDLE): B auto-captures true pose + sphere picks + PnP.
Trackers stepping: N/M when tracker captures exist.
Feature matching stepping: N/M when feature captures exist.

Movement keys are disabled in PLAYBACK, PICK, and while diff overlay (T) is on.
"""

import os
import numpy as np
import glfw  # pyright: ignore[reportMissingImports]
from OpenGL.GL import *

from core.camera   import Camera
from core.terrain  import Terrain
from core.recorder import Recorder, RecorderState
from core.sphere_trackers import SphereTrackers
from picking.picker import Picker
from picking.feature_matcher import FeatureMatcher
from ui.renderer    import Renderer
from utils.gl_helpers import LIGHTING_PRE, LIGHTING_RUN, LIGHTING_DEFAULT


class AppMode:
    NAVIGATE = "NAVIGATE"
    PLAYBACK = "PLAYBACK"
    PICK     = "PICK"
    TRACKERS = "TRACKERS"
    FEATURE  = "FEATURE"


class FeaturePhase:
    PRE = "PRE"
    RUN = "RUN"


class App:
    """Wires all subsystems together and drives the event loop."""

    def __init__(self, window, win_w: int, win_h: int):
        self.window = window
        self.win_w  = win_w
        self.win_h  = win_h
        self.mode   = AppMode.NAVIGATE

        # Heightmap path from environment (set by main.py CLI arg)
        hmap_path = os.environ.get("HEIGHTMAP_PATH", None)

        # subsystems
        self.terrain  = Terrain(heightmap_path=hmap_path)
        self.camera   = Camera(position=np.array([0.0, 4.0, 8.0]))
        self.recorder = Recorder()
        self.picker   = Picker(fov_deg=Renderer.FOV)
        self.renderer = Renderer(win_w, win_h)
        self.sphere_trackers = SphereTrackers.from_terrain(self.terrain)
        self.feature_matcher = FeatureMatcher(fov_deg=Renderer.FOV)
        self.feature_phase = FeaturePhase.PRE
        self._feature_matches_display: list[dict] = []

        # Initial GL state
        glClearColor(0.12, 0.14, 0.18, 1.0)
        glEnable(GL_DEPTH_TEST)
        glDepthFunc(GL_LEQUAL)

        # Key-repeat tracking
        self._pressed: set[int] = set()

        # Per-playback-pose pick snapshots (session-only)
        self._picks_per_pose: dict[int, dict] = {}

        # Show 2D plus-markers after tracker capture until user moves
        self._show_tracker_markers: bool = False

    # GLFW callbacks

    def on_resize(self, window, w: int, h: int):
        self.win_w = w
        self.win_h = h
        self.renderer.on_resize(w, h)

    def on_key(self, window, key, scancode, action, mods):
        if action == glfw.PRESS:
            self._pressed.add(key)
            self._handle_press(key, mods)
        elif action == glfw.RELEASE:
            self._pressed.discard(key)

    def on_mouse_button(self, window, button, action, mods):
        if button == glfw.MOUSE_BUTTON_LEFT and action == glfw.PRESS:
            if self.mode == AppMode.PICK:
                self._do_pick()

    # key dispatch

    def _handle_press(self, key: int, mods: int):
        # ESC always quits
        if key == glfw.KEY_ESCAPE:
            glfw.set_window_should_close(self.window, True)
            return

        ctrl = bool(mods & glfw.MOD_CONTROL)

        # R key
        if key == glfw.KEY_R:
            if ctrl:
                # Ctrl+R → enter/exit playback
                if self.recorder.state == RecorderState.PLAYBACK:
                    self._save_picks_for_pose(self.recorder.playback_index)
                    self.recorder.exit_playback()
                    self.mode = AppMode.NAVIGATE
                else:
                    self.recorder.enter_playback()
                    if self.recorder.state == RecorderState.PLAYBACK:
                        self.mode = AppMode.PLAYBACK
                        # Load first pose and its picks
                        if self.recorder.poses:
                            self.camera.set_pose(self.recorder.poses[0])
                            self._load_picks_for_pose(self.recorder.playback_index)
            else:
                self.recorder.toggle_record()
                if self.recorder.state == RecorderState.IDLE:
                    if self.mode == AppMode.NAVIGATE:
                        pass   # just stopped recording
                else:
                    self.mode = AppMode.NAVIGATE  # stay in navigate while recording

        # B key: navigation bookmark, tracker capture, or feature capture
        elif key == glfw.KEY_B:
            if self.mode == AppMode.FEATURE and self.feature_phase == FeaturePhase.RUN:
                self._capture_feature_frame()
            elif self.mode == AppMode.TRACKERS:
                self._capture_tracker_frame()
            elif self.recorder.state == RecorderState.RECORDING:
                self.recorder.bookmark(self.camera)

        # ENTER: capture reference view in feature matching Pre phase
        elif key == glfw.KEY_ENTER:
            if self.mode == AppMode.FEATURE and self.feature_phase == FeaturePhase.PRE:
                self._capture_reference_view()

        # V: transition from Pre to Run phase in feature matching mode
        elif key == glfw.KEY_V:
            if self.mode == AppMode.FEATURE and self.feature_phase == FeaturePhase.PRE:
                if self.feature_matcher.num_reference_features < 4:
                    print("[App] Need ≥4 reference features. "
                          "Press ENTER at more views first.")
                else:
                    self.feature_phase = FeaturePhase.RUN
                    print("[App] Feature matching RUN phase. "
                          "Fly around and press B to capture.")

        # N/M: step tracker or feature timesteps (when not in playback)
        elif key == glfw.KEY_N:
            if self.recorder.state == RecorderState.PLAYBACK:
                pass
            elif self.mode == AppMode.FEATURE and self.recorder.feature_true_poses:
                if self.recorder.step_feature_forward(self.camera, self.picker):
                    self._load_feature_step_display()
            elif self.mode == AppMode.TRACKERS:
                if self.recorder.step_tracker_forward(self.camera, self.picker):
                    self._show_tracker_markers = True
        elif key == glfw.KEY_M:
            if self.recorder.state == RecorderState.PLAYBACK:
                pass
            elif self.mode == AppMode.FEATURE and self.recorder.feature_true_poses:
                if self.recorder.step_feature_backward(self.camera, self.picker):
                    self._load_feature_step_display()
            elif self.mode == AppMode.TRACKERS:
                if self.recorder.step_tracker_backward(self.camera, self.picker):
                    self._show_tracker_markers = True

        # P key: toggle pick mode
        elif key == glfw.KEY_P:
            if self.mode == AppMode.PICK:
                if self.recorder.state == RecorderState.PLAYBACK:
                    self._save_picks_for_pose(self.recorder.playback_index)
                    self.mode = AppMode.PLAYBACK
                else:
                    self.picker.clear()
                    self.mode = AppMode.NAVIGATE
                print("[App] Pick mode OFF")
            else:
                self.mode = AppMode.PICK
                self.picker.true_camera = Camera()
                self.picker.true_camera.set_pose(self.camera.get_pose())
                print("[App] Pick mode ON — click Camera View (2D), "
                      "then Global View (3D).")

        # C key: compute pose
        elif key == glfw.KEY_C:
            _, _, vp_w, vp_h = self.renderer.camera_viewport
            self.picker.compute_pose(vp_w, vp_h)

        # T key: toggle diff overlay (only at a calculated capture pose)
        elif key == glfw.KEY_T:
            if self.renderer.show_diff:
                self.renderer.toggle_diff()
            elif self._can_use_diff():
                self.renderer.toggle_diff()
            else:
                print("[App] Diff requires a calculated pose — use N/M to step "
                      "a capture, or compute pose (C) while at the true view.")

        # O key: toggle camera-view crosshair
        elif key == glfw.KEY_O:
            self.renderer.toggle_crosshair()

        # F key: toggle Feature Matching Mode (Mode D)
        elif key == glfw.KEY_F:
            if self.mode == AppMode.FEATURE:
                self.mode = AppMode.NAVIGATE
                self.feature_phase = FeaturePhase.PRE
                self.feature_matcher.clear()
                self.recorder.clear_features()
                self.picker.clear()
                self._feature_matches_display.clear()
                print("[App] Feature Matching Mode OFF.")
            else:
                if self.mode == AppMode.TRACKERS:
                    self.recorder.clear_trackers()
                self.mode = AppMode.FEATURE
                self.feature_phase = FeaturePhase.PRE
                self.feature_matcher.clear()
                self.recorder.clear_features()
                self.picker.clear()
                self._feature_matches_display.clear()
                print("[App] Feature Matching Mode ON (Pre phase). "
                      "Navigate and press ENTER to capture reference views.")

        # X key: toggle Trackers Mode
        elif key == glfw.KEY_X:
            if self.mode == AppMode.TRACKERS:
                self.mode = AppMode.NAVIGATE
                self.recorder.clear_trackers()
                self.picker.clear()
                self._show_tracker_markers = False
                print("[App] Trackers Mode OFF. Saved positions removed.")
            else:
                if self.mode == AppMode.FEATURE:
                    self.feature_matcher.clear()
                    self.recorder.clear_features()
                    self._feature_matches_display.clear()
                self.mode = AppMode.TRACKERS
                self.recorder.clear_trackers()
                self.picker.clear()
                self._show_tracker_markers = False
                print("[App] Trackers Mode ON. Press B to capture.")

        # Arrow/page keys during playback (works in PLAYBACK and PICK modes)
        elif self.recorder.state == RecorderState.PLAYBACK:
            old_idx = self.recorder.playback_index
            if key == glfw.KEY_RIGHT or key == glfw.KEY_PAGE_UP:
                self.recorder.step_forward(self.camera)
            elif key == glfw.KEY_LEFT or key == glfw.KEY_PAGE_DOWN:
                self.recorder.step_backward(self.camera)
            if self.recorder.playback_index != old_idx:
                self._save_picks_for_pose(old_idx)
                self._load_picks_for_pose(self.recorder.playback_index)
                if self.mode == AppMode.PICK:
                    self.picker.true_camera = Camera()
                    self.picker.true_camera.set_pose(self.camera.get_pose())

    @staticmethod
    def _poses_match(a: dict, b: dict,
                     pos_eps: float = 0.08, quat_eps: float = 0.02) -> bool:
        """True if two camera poses are effectively the same."""
        if np.linalg.norm(a["position"] - b["position"]) > pos_eps:
            return False
        dot = abs(float(np.dot(a["orientation"], b["orientation"])))
        return dot > 1.0 - quat_eps

    def _calculated_reference_pose(self) -> dict | None:
        """True pose for the current calculated viewpoint, if any."""
        if self.mode == AppMode.PICK and self.picker.true_camera is not None:
            return self.picker.true_camera.get_pose()
        if self.recorder.tracker_true_poses:
            idx = self.recorder.tracker_index
            return self.recorder.tracker_true_poses[idx]
        if self.recorder.feature_true_poses:
            idx = self.recorder.feature_index
            return self.recorder.feature_true_poses[idx]
        if self.picker.true_camera is not None:
            return self.picker.true_camera.get_pose()
        return None

    def _can_use_diff(self) -> bool:
        """Diff is allowed only when a computed pose exists and camera is at it."""
        if self.picker.computed_camera is None:
            return False
        ref = self._calculated_reference_pose()
        if ref is None:
            return False
        return self._poses_match(self.camera.get_pose(), ref)

    # continuous movement (per-frame, respects key-repeat)

    def _handle_held_keys(self):
        if self.mode in (AppMode.PLAYBACK, AppMode.PICK):
            return   # arrow keys have different meanings; block movement
        if self.renderer.show_diff:
            return   # exit diff with T before flying again

        p = self._pressed
        movement_keys = (
            glfw.KEY_PAGE_UP, glfw.KEY_PAGE_DOWN,
            glfw.KEY_LEFT, glfw.KEY_RIGHT,
            glfw.KEY_UP, glfw.KEY_DOWN,
            glfw.KEY_COMMA, glfw.KEY_PERIOD,
            glfw.KEY_Q, glfw.KEY_A, glfw.KEY_E, glfw.KEY_D,
            glfw.KEY_W, glfw.KEY_S,
        )
        if self._show_tracker_markers and any(k in p for k in movement_keys):
            self.picker.picks.clear()
            self.picker.pending_pt2d = None
            self._show_tracker_markers = False

        if self.mode == AppMode.FEATURE and self.feature_phase == FeaturePhase.RUN:
            if any(k in p for k in movement_keys):
                self._feature_matches_display.clear()
                self.picker.computed_camera = None

        if glfw.KEY_PAGE_UP   in p: self.camera.move_up()
        if glfw.KEY_PAGE_DOWN in p: self.camera.move_down()
        if glfw.KEY_LEFT  in p: self.camera.yaw_left()
        if glfw.KEY_RIGHT in p: self.camera.yaw_right()

        # Gimbal pitch
        if glfw.KEY_UP   in p: self.camera.pitch_up()
        if glfw.KEY_DOWN in p: self.camera.pitch_down()

        # Vertical (alternate keys)
        if glfw.KEY_COMMA  in p: self.camera.move_down()   # '<'
        if glfw.KEY_PERIOD in p: self.camera.move_up()     # '>'

        # Optional strafe: A/D (plus Q/E), forward/back: W/S
        if glfw.KEY_Q in p or glfw.KEY_A in p: self.camera.strafe_left()
        if glfw.KEY_E in p or glfw.KEY_D in p: self.camera.strafe_right()
        if glfw.KEY_W in p: self.camera.move_forward()
        if glfw.KEY_S in p: self.camera.move_backward()

    def _save_picks_for_pose(self, index: int):
        self._picks_per_pose[index] = self.picker.snapshot()

    def _load_picks_for_pose(self, index: int):
        self.picker.restore(self._picks_per_pose.get(index), quiet=True)

    def _capture_tracker_frame(self):
        """Auto-pick spheres, run PnP, store true + computed poses."""
        if self.mode != AppMode.TRACKERS:
            print("[App] Must be in Trackers Mode to capture.")
            return

        _, _, vp_w, vp_h = self.renderer.camera_viewport
        true_pose = self.camera.get_pose()

        n = self.picker.auto_pick_spheres(
            self.sphere_trackers, self.terrain,
            self.camera.apply, vp_w, vp_h)

        if n < 4:
            print(f"[App] Only {n} sphere(s) visible; need ≥4 for PnP.")
            return

        self.picker.true_camera = Camera()
        self.picker.true_camera.set_pose(true_pose)
        computed = self.picker.compute_pose(vp_w, vp_h)
        if computed is None:
            print("[App] Tracker capture failed — pose not saved.")
            return

        self.recorder.bookmark_tracker_pair(
            true_pose, computed.get_pose(), self.picker.snapshot())
        self._show_tracker_markers = True

    def _lighting_mode(self) -> str:
        # Temporarily disable lighting difficulty for better matching
        # if self.mode == AppMode.FEATURE:
        #     if self.feature_phase == FeaturePhase.PRE:
        #         return LIGHTING_PRE
        #     elif self.feature_phase == FeaturePhase.RUN:
        #         return LIGHTING_RUN
        return LIGHTING_DEFAULT

    def _capture_reference_view(self):
        """Pre phase: ORB detect + pick 3D for each keypoint, store in reference DB."""
        if self.mode != AppMode.FEATURE or self.feature_phase != FeaturePhase.PRE:
            return

        _, _, vp_w, vp_h = self.renderer.camera_viewport
        pose = self.camera.get_pose()

        image = self.renderer.grab_camera_view(
            self.terrain, self.camera, self._lighting_mode())

        keypoints, descriptors = self.feature_matcher.detect_keypoints(image)
        if descriptors is None or len(keypoints) < 4:
            print("[App] Too few ORB features in this view — try another angle.")
            return

        pts2d = np.array([kp.pt for kp in keypoints], dtype=np.float64)
        correspondences = self.picker.get_3d_points_from_camera_keypoints(
            pts2d, self.camera.apply, self.terrain, vp_w, vp_h)

        if len(correspondences) < 4:
            print(f"[App] Only {len(correspondences)} mappable features "
                  f"(need ≥4). Try a view with more terrain visible.")
            return

        n = self.feature_matcher.add_reference_view(image, pose, correspondences)
        print(f"[App] Reference view {self.feature_matcher.num_reference_views} "
              f"captured: {n} features "
              f"(total {self.feature_matcher.num_reference_features}).")

    def _capture_feature_frame(self):
        """Run phase: record true pose + estimate pose via ORB matching + PnP."""
        if self.mode != AppMode.FEATURE or self.feature_phase != FeaturePhase.RUN:
            return

        _, _, vp_w, vp_h = self.renderer.camera_viewport
        true_pose = self.camera.get_pose()

        image = self.renderer.grab_camera_view(
            self.terrain, self.camera, self._lighting_mode())

        computed, matches, rvec, tvec = self.feature_matcher.estimate_pose(
            image, vp_w, vp_h)
        if computed is None:
            print("[App] Feature capture failed — pose not saved.")
            return

        self.picker.true_camera = Camera()
        self.picker.true_camera.set_pose(true_pose)
        self.picker.computed_camera = computed
        self.picker.rvec = rvec
        self.picker.tvec = tvec

        snapshot = {
            "true_camera": self.picker._copy_camera(self.picker.true_camera),
            "computed_camera": self.picker._copy_camera(computed),
            "rvec": self.picker.rvec.copy(),
            "tvec": self.picker.tvec.copy(),
            "matches": [
                {
                    "pt2d": m["pt2d"].copy(),
                    "pt3d": m["pt3d"].copy(),
                    "ref_pt2d": m.get("ref_pt2d", m["pt2d"]).copy(),
                }
                for m in matches
            ],
        }

        self.recorder.bookmark_feature_pair(
            true_pose, computed.get_pose(), snapshot)
        self._feature_matches_display = matches
        self.picker.picks = [
            {"pt2d": m["pt2d"].copy(), "pt3d": m["pt3d"].copy()}
            for m in matches
        ]

    def _load_feature_step_display(self):
        idx = self.recorder.feature_index
        snap = self.recorder.feature_snapshots[idx]
        self._feature_matches_display = snap.get("matches", [])

    # picking

    def _do_pick(self):
        mx, my = glfw.get_cursor_pos(self.window)
        mx, my = int(mx), int(my)

        # GL y-coordinate is inverted vs GLFW cursor position
        # GLFW: y=0 top; GL: y=0 bottom
        gl_mx = mx
        gl_my = self.win_h - 1 - my

        cvx, cvy, cvw, cvh = self.renderer.camera_viewport
        local_x = gl_mx - cvx
        local_y = gl_my - cvy
        if 0 <= local_x < cvw and 0 <= local_y < cvh:
            self.picker.pick_2d(local_x, local_y, cvh)
            return

        gvx, gvy, gvw, gvh = self.renderer.global_viewport
        if (gvx <= gl_mx < gvx + gvw and gvy <= gl_my < gvy + gvh):
            self.picker.pick_3d(
                mouse_x=gl_mx, mouse_y=gl_my,
                viewport_x=gvx, viewport_y=gvy,
                viewport_w=gvw, viewport_h=gvh,
                apply_view=self.renderer.apply_global_camera,
                terrain=self.terrain,
            )

    # update

    def update(self):
        self._handle_held_keys()

    # render

    def render(self):
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)

        state = {
            "mode":         self.mode,
            "picks":        len(self.picker.picks),
            "pending_2d":   self.picker.pending_pt2d is not None,
            "record_state": self.recorder.state.name,
            "cam_pos":      self.camera.position,
            "show_tracker_markers": self._show_tracker_markers,
            "feature_phase": (
                self.feature_phase if self.mode == AppMode.FEATURE else None),
            "ref_features": (
                self.feature_matcher.num_reference_features
                if self.mode == AppMode.FEATURE else None),
            "ref_views": (
                self.feature_matcher.num_reference_views
                if self.mode == AppMode.FEATURE else None),
            "feature_matches": (
                self._feature_matches_display
                if self.mode == AppMode.FEATURE else None),
        }
        if self.recorder.state == RecorderState.PLAYBACK and self.recorder.poses:
            idx = self.recorder.playback_index
            state["playback_pose"] = f"{idx + 1}/{len(self.recorder.poses)}"
        if self.recorder.tracker_true_poses:
            idx = self.recorder.tracker_index
            n = len(self.recorder.tracker_true_poses)
            state["tracker_step"] = f"{idx + 1}/{n}"
        if self.recorder.feature_true_poses:
            idx = self.recorder.feature_index
            n = len(self.recorder.feature_true_poses)
            state["feature_step"] = f"{idx + 1}/{n}"

        show_spheres = self.sphere_trackers if self.mode == AppMode.TRACKERS else None
        lighting = self._lighting_mode()

        self.renderer.render_global(
            self.terrain, self.camera,
            self.recorder, self.picker, state,
            show_spheres, lighting_mode=lighting)

        self.renderer.render_camera_view(
            self.terrain, self.camera,
            self.picker, state,
            show_spheres, lighting_mode=lighting)

        self.renderer.render_hud(state)
