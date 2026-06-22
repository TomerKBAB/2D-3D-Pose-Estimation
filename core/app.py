"""
Top-level application controller.

  • Owns the Camera, Terrain, Recorder, Picker, and Renderer.
  • Routes GLFW keyboard / mouse events to the appropriate subsystem.
  • Drives the update / render loop.

Application Modes
-----------------
  NAVIGATE  – default; WASD/arrows/page keys move the camera; R records poses.
  TRACKERS  – I (from Navigate only); B auto-captures spheres + PnP; N/M step.
  PLAYBACK  – Ctrl+R; Left/Right or Page Up/Down step recorded poses.
  PICK      – P; manual 2D (Camera View) then 3D (Global View); C runs solvePnP.

Feature matching (F): PRE builds landmark map; RUN uses B for match + PnP.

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
from core.feature_map import FeatureMap
from picking.picker import Picker
from picking import feature_matcher
from ui.renderer    import Renderer


class AppMode:
    NAVIGATE = "NAVIGATE"
    TRACKERS = "TRACKERS"
    PLAYBACK = "PLAYBACK"
    PICK     = "PICK"


class FeaturePhase:
    OFF = "OFF"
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
        self._heightmap_path = os.environ.get("HEIGHTMAP_PATH", None)

        # subsystems
        self.terrain  = Terrain(heightmap_path=self._heightmap_path)
        self.camera   = Camera(position=np.array([0.0, 4.0, 8.0]))
        self.recorder = Recorder()
        self.picker   = Picker(fov_deg=Renderer.FOV)
        self.renderer = Renderer(win_w, win_h)
        self.sphere_trackers = SphereTrackers.from_terrain(self.terrain)
        self.feature_map = FeatureMap()

        self._feature_phase = FeaturePhase.OFF
        self._feature_resumed = False

        # Initial GL state
        glClearColor(0.12, 0.14, 0.18, 1.0)
        glEnable(GL_DEPTH_TEST)
        glDepthFunc(GL_LEQUAL)

        # Key-repeat tracking
        self._pressed: set[int] = set()

        # Per-playback-pose pick snapshots (session-only)
        self._picks_per_pose: dict[int, dict] = {}

        # Show 2D plus-markers after capture until user moves
        self._show_tracker_markers: bool = False

        # Feature RUN: N/M stepped into a saved capture (pose review)
        self._feature_reviewing: bool = False

        # Accumulated Global View scroll (applied once per frame in update)
        self._scroll_pending: float = 0.0
        self._scroll_gl_mx: int = 0
        self._scroll_gl_my: int = 0

    @property
    def feature_phase(self) -> str:
        return self._feature_phase

    # GLFW callbacks

    def _cursor_to_gl(self, mx: float, my: float) -> tuple[int, int]:
        """Map GLFW window cursor to OpenGL framebuffer pixels (origin bottom-left)."""
        win_w, win_h = glfw.get_window_size(self.window)
        fb_w, fb_h = glfw.get_framebuffer_size(self.window)
        if win_w <= 0 or win_h <= 0:
            return int(mx), self.win_h - 1 - int(my)
        sx = fb_w / win_w
        sy = fb_h / win_h
        return int(mx * sx), int((win_h - 1 - my) * sy)

    def on_resize(self, window, w: int, h: int):
        if w <= 0 or h <= 0:
            return
        self.win_w = w
        self.win_h = h
        self.renderer.on_resize(w, h)

    def _sync_framebuffer_size(self):
        fb_w, fb_h = glfw.get_framebuffer_size(self.window)
        if fb_w <= 0 or fb_h <= 0:
            return
        if fb_w != self.renderer.win_w or fb_h != self.renderer.win_h:
            self.on_resize(self.window, fb_w, fb_h)

    def on_key(self, window, key, scancode, action, mods):
        if action == glfw.PRESS:
            self._pressed.add(key)
            self._handle_press(key, mods)
        elif action == glfw.RELEASE:
            self._pressed.discard(key)

    def on_mouse_button(self, window, button, action, mods):
        if button == glfw.MOUSE_BUTTON_LEFT and action == glfw.PRESS:
            mx, my = glfw.get_cursor_pos(self.window)
            gl_mx, gl_my = self._cursor_to_gl(mx, my)
            if self.renderer.hit_test_drone_button(gl_mx, gl_my):
                self.renderer.toggle_global_drone_mode(self.camera)
                mode = "ON" if self.renderer.global_drone_mode else "OFF"
                print(f"[App] Global View drone angle {mode}.")
                return
            if self.mode == AppMode.PICK:
                self._do_pick()

    def on_scroll(self, window, xoffset, yoffset):
        if yoffset == 0:
            return
        mx, my = glfw.get_cursor_pos(self.window)
        gl_mx, gl_my = self._cursor_to_gl(mx, my)
        if not self.renderer.cursor_in_global_3d(gl_mx, gl_my):
            return
        self._scroll_pending += yoffset
        self._scroll_gl_mx = gl_mx
        self._scroll_gl_my = gl_my

    # key dispatch

    def _handle_press(self, key: int, mods: int):
        if key == glfw.KEY_ESCAPE:
            glfw.set_window_should_close(self.window, True)
            return

        ctrl = bool(mods & glfw.MOD_CONTROL)

        if key == glfw.KEY_R:
            if ctrl:
                if self.recorder.state == RecorderState.PLAYBACK:
                    self._save_picks_for_pose(self.recorder.playback_index)
                    self.recorder.exit_playback()
                    self.mode = AppMode.NAVIGATE
                else:
                    self._exit_trackers_mode()
                    self.recorder.enter_playback()
                    if self.recorder.state == RecorderState.PLAYBACK:
                        self.mode = AppMode.PLAYBACK
                        if self.recorder.poses:
                            self.camera.set_pose(self.recorder.poses[0])
                            self._load_picks_for_pose(self.recorder.playback_index)
            else:
                self.recorder.toggle_record()
                if self.recorder.state == RecorderState.IDLE:
                    pass
                else:
                    self._exit_trackers_mode()
                    self.mode = AppMode.NAVIGATE

        elif key == glfw.KEY_B:
            if self.recorder.state == RecorderState.RECORDING:
                self.recorder.bookmark(self.camera)
            elif self.recorder.state == RecorderState.IDLE:
                if self._feature_phase == FeaturePhase.RUN:
                    self._capture_feature_frame()
                elif self.mode == AppMode.TRACKERS:
                    self._capture_tracker_frame()

        elif key == glfw.KEY_I:
            self._toggle_trackers_mode()

        elif key == glfw.KEY_F:
            self._cycle_feature_phase()

        elif key == glfw.KEY_V:
            if self._feature_phase == FeaturePhase.PRE:
                self._register_feature_view()

        elif key == glfw.KEY_ENTER:
            if self._feature_phase == FeaturePhase.PRE:
                self._enter_feature_run()

        elif key == glfw.KEY_N:
            if self.recorder.state != RecorderState.PLAYBACK:
                stepped = False
                if self._feature_phase == FeaturePhase.PRE:
                    stepped = self._step_feature_view(+1)
                elif (self._feature_phase == FeaturePhase.RUN
                        and self.recorder.feature_true_poses):
                    stepped = self.recorder.step_feature_forward(
                        self.camera, self.picker)
                elif (self.mode == AppMode.TRACKERS
                        and self.recorder.tracker_true_poses):
                    stepped = self.recorder.step_tracker_forward(
                        self.camera, self.picker)
                if stepped:
                    if self._feature_phase == FeaturePhase.RUN:
                        self._feature_reviewing = True
                    elif self._feature_phase != FeaturePhase.PRE:
                        self._show_tracker_markers = True

        elif key == glfw.KEY_M:
            if self.recorder.state != RecorderState.PLAYBACK:
                stepped = False
                if self._feature_phase == FeaturePhase.PRE:
                    stepped = self._step_feature_view(-1)
                elif (self._feature_phase == FeaturePhase.RUN
                        and self.recorder.feature_true_poses):
                    stepped = self.recorder.step_feature_backward(
                        self.camera, self.picker)
                elif (self.mode == AppMode.TRACKERS
                        and self.recorder.tracker_true_poses):
                    stepped = self.recorder.step_tracker_backward(
                        self.camera, self.picker)
                if stepped:
                    if self._feature_phase == FeaturePhase.RUN:
                        self._feature_reviewing = True
                    elif self._feature_phase != FeaturePhase.PRE:
                        self._show_tracker_markers = True

        elif key == glfw.KEY_P:
            if self.mode == AppMode.PICK:
                if self.recorder.state == RecorderState.PLAYBACK:
                    self._save_picks_for_pose(self.recorder.playback_index)
                    self.mode = AppMode.PLAYBACK
                else:
                    self.picker.clear()
                    self.feature_map.clear_pending()
                    self.mode = AppMode.NAVIGATE
                print("[App] Pick mode OFF")
            else:
                self._exit_trackers_mode()
                self.mode = AppMode.PICK
                self.picker.true_camera = Camera()
                self.picker.true_camera.set_pose(self.camera.get_pose())
                if self._feature_phase == FeaturePhase.PRE:
                    print("[App] Feature pick ON — snap keypoint in Camera View, "
                          "then Global View (3D).")
                else:
                    print("[App] Pick mode ON — click Camera View (2D), "
                          "then Global View (3D).")

        elif key == glfw.KEY_C:
            _, _, vp_w, vp_h = self.renderer.camera_viewport
            self.picker.compute_pose(vp_w, vp_h)

        elif key == glfw.KEY_T:
            if self.renderer.show_diff:
                self.renderer.toggle_diff()
            elif self._can_use_diff():
                self.renderer.toggle_diff()
            else:
                print("[App] Diff requires a calculated pose — use N/M to step "
                      "a capture, or compute pose (C) while at the true view.")

        elif key == glfw.KEY_O:
            self.renderer.toggle_crosshair()

        elif key == glfw.KEY_X:
            if self.recorder.state == RecorderState.PLAYBACK:
                self.picker.clear()
                self._picks_per_pose.pop(self.recorder.playback_index, None)
            else:
                self.picker.clear()
                self.feature_map.clear_pending()

        elif key == glfw.KEY_HOME:
            self.renderer.reset_global_view(
                self.terrain, self.recorder, self.camera)
            print("[App] Global View reset to auto-fit.")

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

    def _exit_trackers_mode(self):
        if self.mode != AppMode.TRACKERS:
            return
        if self.renderer.show_diff:
            self.renderer.toggle_diff()
        self._show_tracker_markers = False
        self.mode = AppMode.NAVIGATE

    def _toggle_trackers_mode(self):
        if self.mode == AppMode.TRACKERS:
            if self.renderer.show_diff:
                self.renderer.toggle_diff()
            self._show_tracker_markers = False
            self.mode = AppMode.NAVIGATE
            print("[App] Trackers mode OFF")
            return

        if self.mode != AppMode.NAVIGATE:
            print("[App] Enter Trackers from Navigate mode.")
            return
        if self._feature_phase != FeaturePhase.OFF:
            print("[App] Exit Feature mode first.")
            return
        if self.recorder.state != RecorderState.IDLE:
            print("[App] Exit recording/playback before Trackers mode.")
            return

        self.mode = AppMode.TRACKERS
        print("[App] Trackers mode ON")

    def _cycle_feature_phase(self):
        if self._feature_phase == FeaturePhase.OFF:
            self._exit_trackers_mode()
            self._feature_phase = FeaturePhase.PRE
            self._feature_resumed = False
            self._load_feature_db_on_pre()
            print("[App] Feature Mode PRE — V: register view, P: map landmarks, "
                  "N/M: step saved views.")
        elif self._feature_phase == FeaturePhase.PRE:
            if not self._enter_feature_run():
                print("[App] <4 landmarks. Skipping RUN and turning Feature Mode OFF.")
                self._save_feature_db()
                self.picker.picks.clear()
                self.picker.trackers.clear()
                self.picker.clear_pending_pt2d()
                self._show_tracker_markers = False
                self.feature_map.clear_pending()
                self._feature_phase = FeaturePhase.OFF
        else:
            self._save_feature_db()
            self.picker.picks.clear()
            self.picker.trackers.clear()
            self.picker.clear_pending_pt2d()
            self._show_tracker_markers = False
            self.feature_map.clear_pending()
            self._feature_phase = FeaturePhase.OFF
            print("[App] Feature Mode OFF.")

    def _enter_feature_run(self) -> bool:
        if self.feature_map.landmark_count < 4:
            print(f"[App] Need ≥4 landmarks, have {self.feature_map.landmark_count}.")
            return False
        self._save_feature_db()
        self._feature_phase = FeaturePhase.RUN
        print("[App] Feature Mode RUN — alternate lighting ON; B: capture pose.")
        return True

    def _terrain_meta(self) -> dict:
        return {
            "width": self.terrain.width,
            "depth": self.terrain.depth,
            "scale_xz": self.terrain.scale_xz,
            "scale_y": self.terrain.scale_y,
        }

    def _feature_db_path(self) -> str:
        hmap = self.terrain.heightmap_path
        if hmap:
            map_id = os.path.splitext(os.path.basename(hmap))[0]
        else:
            map_id = "synthetic"
        return os.path.join("data", "feature_maps", f"{map_id}.json")

    def _save_feature_db(self):
        if self._feature_phase == FeaturePhase.OFF:
            return
        self.feature_map.save_to_json(
            self._feature_db_path(),
            self._terrain_meta(),
            self.terrain.heightmap_path,
        )

    def _load_feature_db_on_pre(self):
        path = self._feature_db_path()
        if not self.feature_map.load_from_json(path, self._terrain_meta()):
            return

        self._feature_resumed = True
        pose = self.camera.get_pose()
        matched = self.feature_map.find_view_at_pose(pose)
        if matched is not None:
            self.feature_map.activate_view(matched.view_index)
            _, _, vp_w, vp_h = self.renderer.camera_viewport
            self.feature_map.sync_picks_to_picker(
                self.picker, vp_w=vp_w, vp_h=vp_h)
            self._show_tracker_markers = True
        elif self.feature_map.active_view_index >= 0:
            self.feature_map.activate_view(self.feature_map.active_view_index)

    def _open_feature_view(self, index: int) -> bool:
        """Move camera to reference view index, recompute ORB, show saved picks."""
        views = self.feature_map.reference_views
        if not views:
            print("[App] No saved reference views — press V to register one.")
            return False
        if index < 0 or index >= len(views):
            return False
        view = views[index]
        self.camera.set_pose(view.pose)
        vp_x, vp_y, vp_w, vp_h = self.renderer.camera_viewport
        rgb = self.renderer.grab_camera_view(
            self.terrain, self.camera,
            vp_x, vp_y, vp_w, vp_h,
            sphere_trackers=self.sphere_trackers,
            use_alt_lighting=False,
        )
        self.feature_map.register_view(view.pose, rgb, vp_w=vp_w, vp_h=vp_h)
        self.feature_map.sync_picks_to_picker(
            self.picker, vp_w=vp_w, vp_h=vp_h)
        self._show_tracker_markers = True
        print(f"[App] Reference view {index + 1}/{len(views)} "
              f"({len(view.picks)} pick(s)).")
        return True

    def _step_feature_view(self, delta: int) -> bool:
        views = self.feature_map.reference_views
        if not views:
            print("[App] No saved reference views — press V to register one.")
            return False
        cur = self.feature_map.active_view_index
        if cur < 0:
            target = 0
        else:
            target = max(0, min(cur + delta, len(views) - 1))
        if target == cur and self._show_tracker_markers:
            return False
        return self._open_feature_view(target)

    def _register_feature_view(self):
        if self.mode == AppMode.PICK:
            print("[App] Exit pick mode before registering a view.")
            return

        pose = self.camera.get_pose()
        existing = self.feature_map.find_view_at_pose(pose)
        if existing is not None:
            self._open_feature_view(existing.view_index)
            return

        vp_x, vp_y, vp_w, vp_h = self.renderer.camera_viewport
        rgb = self.renderer.grab_camera_view(
            self.terrain, self.camera,
            vp_x, vp_y, vp_w, vp_h,
            sphere_trackers=self.sphere_trackers,
            use_alt_lighting=False,
        )
        self.feature_map.register_view(pose, rgb, vp_w=vp_w, vp_h=vp_h)
        self.feature_map.sync_picks_to_picker(
            self.picker, vp_w=vp_w, vp_h=vp_h)
        self._show_tracker_markers = True
        self._save_feature_db()

    @staticmethod
    def _poses_match(a: dict, b: dict,
                     pos_eps: float = 0.08, quat_eps: float = 0.02) -> bool:
        if np.linalg.norm(a["position"] - b["position"]) > pos_eps:
            return False
        dot = abs(float(np.dot(a["orientation"], b["orientation"])))
        return dot > 1.0 - quat_eps

    def _calculated_reference_pose(self) -> dict | None:
        if self.mode == AppMode.PICK and self.picker.true_camera is not None:
            return self.picker.true_camera.get_pose()
        if (self._feature_phase == FeaturePhase.RUN
                and self.recorder.feature_true_poses):
            idx = self.recorder.feature_index
            return self.recorder.feature_true_poses[idx]
        if self.recorder.tracker_true_poses:
            idx = self.recorder.tracker_index
            return self.recorder.tracker_true_poses[idx]
        if self.picker.true_camera is not None:
            return self.picker.true_camera.get_pose()
        return None

    def _can_use_diff(self) -> bool:
        if self.picker.computed_camera is None:
            return False
        ref = self._calculated_reference_pose()
        if ref is None:
            return False
        return self._poses_match(self.camera.get_pose(), ref)

    def _handle_held_keys(self):
        if self.mode in (AppMode.PLAYBACK, AppMode.PICK):
            return
        if self.renderer.show_diff:
            return

        p = self._pressed
        movement_keys = (
            glfw.KEY_PAGE_UP, glfw.KEY_PAGE_DOWN,
            glfw.KEY_LEFT, glfw.KEY_RIGHT,
            glfw.KEY_UP, glfw.KEY_DOWN,
            glfw.KEY_COMMA, glfw.KEY_PERIOD,
            glfw.KEY_Q, glfw.KEY_A, glfw.KEY_E, glfw.KEY_D,
            glfw.KEY_W, glfw.KEY_S,
        )
        if any(k in p for k in movement_keys):
            if self._feature_phase == FeaturePhase.RUN:
                if self._feature_reviewing or self.picker.computed_camera is not None:
                    self.picker.clear()
                    self._feature_reviewing = False
            elif self._show_tracker_markers:
                self.picker.picks.clear()
                self.picker.trackers.clear()
                self.picker.clear_pending_pt2d()
                self._show_tracker_markers = False

        if glfw.KEY_PAGE_UP   in p: self.camera.move_up()
        if glfw.KEY_PAGE_DOWN in p: self.camera.move_down()
        if glfw.KEY_LEFT  in p: self.camera.yaw_left()
        if glfw.KEY_RIGHT in p: self.camera.yaw_right()
        if glfw.KEY_UP   in p: self.camera.pitch_up()
        if glfw.KEY_DOWN in p: self.camera.pitch_down()
        if glfw.KEY_COMMA  in p: self.camera.move_down()
        if glfw.KEY_PERIOD in p: self.camera.move_up()
        if glfw.KEY_Q in p or glfw.KEY_A in p: self.camera.strafe_left()
        if glfw.KEY_E in p or glfw.KEY_D in p: self.camera.strafe_right()
        if glfw.KEY_W in p: self.camera.move_forward()
        if glfw.KEY_S in p: self.camera.move_backward()

    def _save_picks_for_pose(self, index: int):
        _, _, vp_w, vp_h = self.renderer.camera_viewport
        self._picks_per_pose[index] = self.picker.snapshot(vp_w, vp_h)

    def _load_picks_for_pose(self, index: int):
        self.picker.restore(self._picks_per_pose.get(index), quiet=True)

    def _capture_tracker_frame(self):
        if self.mode != AppMode.TRACKERS:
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
            true_pose, computed.get_pose(), self.picker.snapshot(vp_w, vp_h))
        self._show_tracker_markers = True

    def _capture_feature_frame(self):
        if self.mode == AppMode.PICK:
            print("[App] Exit pick mode before feature capture.")
            return

        if self.feature_map.landmark_count < 4:
            print(f"[App] Need ≥4 landmarks, have {self.feature_map.landmark_count}.")
            return

        vp_x, vp_y, vp_w, vp_h = self.renderer.camera_viewport
        true_pose = self.camera.get_pose()

        rgb = self.renderer.grab_camera_view(
            self.terrain, self.camera,
            vp_x, vp_y, vp_w, vp_h,
            sphere_trackers=self.sphere_trackers,
            use_alt_lighting=True,
        )

        kps, desc = feature_matcher.detect_and_compute(
            self.feature_map.detector, rgb)
        correspondences = self.feature_map.match_view(kps, desc)

        if len(correspondences) < 4:
            correspondences = self.feature_map.match_view(kps, desc, ratio=0.9)
            if len(correspondences) >= 4:
                print("[App] Feature match recovered with relaxed ratio test.")

        if len(correspondences) < 4:
            print(f"[App] Only {len(correspondences)} match(es); need ≥4 for PnP.")
            return

        self.picker.set_correspondences(
            correspondences, viewport_w=vp_w, viewport_h=vp_h)
        self.picker.true_camera = Camera()
        self.picker.true_camera.set_pose(true_pose)
        computed = self.picker.compute_pose(vp_w, vp_h)
        if computed is None:
            print("[App] Feature capture failed — pose not saved.")
            return

        computed_pose = computed.get_pose()
        true_pos = true_pose["position"]
        comp_pos = computed_pose["position"]
        err = np.linalg.norm(true_pos - comp_pos)
        print(f"[App] True position:     {true_pos.round(4)}")
        print(f"[App] Computed position: {comp_pos.round(4)}")
        print(f"[App] Position error:    {err:.4f}")

        snapshot = self.picker.snapshot(vp_w, vp_h)
        self.recorder.bookmark_feature_pair(true_pose, computed_pose, snapshot)
        self.picker.picks.clear()
        self.picker.trackers.clear()
        self.picker.clear_pending_pt2d()
        self._feature_reviewing = False

    def _do_pick(self):
        mx, my = glfw.get_cursor_pos(self.window)
        gl_mx, gl_my = self._cursor_to_gl(mx, my)

        cvx, cvy, cvw, cvh = self.renderer.camera_viewport
        local_x = gl_mx - cvx
        local_y = gl_my - cvy

        if (0 <= local_x < cvw and 0 <= local_y < cvh
                and self._feature_phase == FeaturePhase.PRE
                and self.mode == AppMode.PICK):
            view = self.feature_map.active_view
            if view is None:
                print("[App] Register a reference view with V first.")
                return
            if not view.keypoints:
                print("[App] No keypoints on active view — press V to register.")
                return
            cv_y = float(cvh - 1 - local_y)
            kp_idx, pt = feature_matcher.snap_to_nearest_keypoint(
                float(local_x), cv_y, view.keypoints)
            if kp_idx is None:
                print("[App] No keypoint near click — try closer to a dot.")
                return
            if not self.feature_map.set_pending_keypoint(kp_idx):
                self.picker.clear_pending_pt2d()
                return
            self.picker.set_pending_pt2d(
                np.array(pt, dtype=np.float64), cvw, cvh)
            return

        if (self.mode == AppMode.PICK
                and 0 <= local_x < cvw and 0 <= local_y < cvh):
            self.picker.pick_2d(local_x, local_y, cvw, cvh)
            return

        gvx, gvy, gvw, gvh = self.renderer.global_viewport
        if gvx <= gl_mx < gvx + gvw and gvy <= gl_my < gvy + gvh:
            if (self._feature_phase == FeaturePhase.PRE
                    and self.mode == AppMode.PICK
                    and self.feature_map.pending_descriptor is not None):
                self._feature_pick_3d(
                    gl_mx, gl_my, gvx, gvy, gvw, gvh)
            elif self.mode == AppMode.PICK:
                self.picker.pick_3d(
                    mouse_x=gl_mx, mouse_y=gl_my,
                    viewport_x=gvx, viewport_y=gvy,
                    viewport_w=gvw, viewport_h=gvh,
                    apply_view=self.renderer.apply_global_camera,
                    terrain=self.terrain,
                    fov_deg=self.renderer.GLOBAL_FOV,
                )

    def _feature_pick_3d(self, mouse_x, mouse_y,
                         viewport_x, viewport_y,
                         viewport_w, viewport_h):
        face_idx = self.picker._pick_face_at_pixel(
            mouse_x, mouse_y,
            viewport_x, viewport_y, viewport_w, viewport_h,
            self.renderer.apply_global_camera,
            self.terrain,
            fov_deg=self.renderer.GLOBAL_FOV,
        )
        if face_idx is None:
            print("[App] No terrain under cursor in Global View.")
            return

        pt3d = self.terrain.get_face_center(face_idx)
        lm = self.feature_map.add_landmark(pt3d)
        if lm is None:
            return

        _, _, vp_w, vp_h = self.renderer.camera_viewport
        self.feature_map.sync_picks_to_picker(
            self.picker, vp_w=vp_w, vp_h=vp_h)
        self._show_tracker_markers = True
        self._save_feature_db()

    def update(self):
        if self._scroll_pending != 0.0:
            self.renderer.zoom_global_at(
                self._scroll_gl_mx, self._scroll_gl_my, self._scroll_pending,
                camera=self.camera)
            self._scroll_pending = 0.0
        self._handle_held_keys()
        if self.renderer.check_exit_drone_on_move(self.camera):
            print("[App] Global View drone angle OFF (drone moved).")

    def render(self):
        self._sync_framebuffer_size()
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)

        feat_label = None
        if self._feature_phase == FeaturePhase.PRE:
            suffix = " (saved)" if self._feature_resumed else ""
            feat_label = (f"FEATURE: PRE  views={self.feature_map.view_count}  "
                          f"landmarks={self.feature_map.landmark_count}/4+{suffix}")
        elif self._feature_phase == FeaturePhase.RUN:
            feat_label = "FEATURE: RUN"

        ref_kps = None
        ref_kp_vp = None
        if self._feature_phase == FeaturePhase.PRE:
            view = self.feature_map.active_view
            if view is not None:
                pose = self.camera.get_pose()
                if (self.mode == AppMode.PICK
                        or self._poses_match(pose, view.pose)):
                    ref_kps = view.keypoints
                    if view.viewport_w > 0 and view.viewport_h > 0:
                        ref_kp_vp = (view.viewport_w, view.viewport_h)

        state = {
            "mode":         self.mode,
            "picks":        len(self.picker.picks),
            "pending_2d":   self.picker.pending_pt2d is not None,
            "record_state": self.recorder.state.name,
            "cam_pos":      self.camera.position,
            "show_tracker_markers": self._show_tracker_markers,
            "feature_phase": feat_label,
            "feature_phase_id": self._feature_phase,
            "feature_run_lighting": self._feature_phase == FeaturePhase.RUN,
            "feature_keypoints": ref_kps,
            "feature_keypoint_viewport": ref_kp_vp,
            "has_recorded_poses": bool(self.recorder.poses),
        }
        if self.recorder.state == RecorderState.PLAYBACK and self.recorder.poses:
            idx = self.recorder.playback_index
            state["playback_pose"] = f"{idx + 1}/{len(self.recorder.poses)}"
        if self.mode == AppMode.TRACKERS and self.recorder.tracker_true_poses:
            idx = self.recorder.tracker_index
            n = len(self.recorder.tracker_true_poses)
            state["tracker_step"] = f"{idx + 1}/{n}"
        if self.recorder.feature_true_poses:
            idx = self.recorder.feature_index
            n = len(self.recorder.feature_true_poses)
            state["feature_step"] = f"{idx + 1}/{n}"
        if (self._feature_phase == FeaturePhase.PRE
                and self.feature_map.view_count > 0):
            idx = self.feature_map.active_view_index
            if idx >= 0:
                state["feature_view_step"] = (
                    f"{idx + 1}/{self.feature_map.view_count}")

        self.renderer.render_global(
            self.terrain, self.camera,
            self.recorder, self.picker, state,
            self.sphere_trackers)

        self.renderer.render_camera_view(
            self.terrain, self.camera,
            self.picker, state,
            self.sphere_trackers)

        self.renderer.render_hud(state)
