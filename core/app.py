"""
Top-level application controller.

  • Owns the Camera, Terrain, Recorder, Picker, and Renderer.
  • Routes GLFW keyboard / mouse events to the appropriate subsystem.
  • Drives the update / render loop.

Application Modes
-----------------
  NAVIGATE  – default; WASD/arrows/page keys move the camera; R records poses.
  TRACKERS  – I (from Navigate only); B auto-captures spheres + PnP; N/M step.
  PLAYBACK  – Ctrl+R from Record; Left/Right or Page Up/Down step recorded poses.
  PICK      – P from Navigation or playback; manual 2D/3D picks; C runs solvePnP.

Feature matching (F): PRE builds landmark map; Enter advances to RUN; B captures in RUN.

Movement keys are disabled in PLAYBACK, PICK, and while diff overlay (T) is on.
"""

import os
import numpy as np
import glfw  # pyright: ignore[reportMissingImports]
from OpenGL.GL import *

from core.camera   import Camera, poses_match
from core.terrain  import Terrain
from core.recorder import Recorder, RecorderState
from core.sphere_trackers import SphereTrackers
from core.feature_map import FeatureMap
from core.app_state import (
    ControlAction,
    ControlContext,
    FEATURE_PRE_PICK,
    FEATURE_RUN,
    TRACKERS,
    TransitionAction,
    apply_transition,
    composite_state,
    evaluate_control,
)
from picking.picker import FEATURE_MIN_INLIERS, Picker
from picking import feature_matcher
from ui.renderer    import Renderer
from utils.gl_helpers import BACKGROUND_COLOR
from utils.user_messages import (
    current_message,
    dismiss_toast,
    is_toast_persistent,
    notify,
    pause_toast,
    resume_toast,
    set_focus_pause,
)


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
        # Only write the map when it changed, and never over a file we
        # failed to read without backing it up first.
        self._feature_db_dirty = False
        self._feature_db_load_refused = False

        # Initial GL state
        glClearColor(*BACKGROUND_COLOR)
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

    def _feature_run_alt_lighting(self) -> bool:
        return self._feature_phase == FeaturePhase.RUN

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

    def on_window_focus(self, window, focused):
        if not current_message():
            return
        set_focus_pause(not focused)

    def on_mouse_button(self, window, button, action, mods):
        if button == glfw.MOUSE_BUTTON_LEFT and action == glfw.PRESS:
            mx, my = glfw.get_cursor_pos(self.window)
            gl_mx, gl_my = self._cursor_to_gl(mx, my)
            toast = current_message()
            if toast and is_toast_persistent():
                fb_w, fb_h = glfw.get_framebuffer_size(self.window)
                if self.renderer.hit_test_toast(gl_mx, gl_my, toast, fb_w, fb_h):
                    dismiss_toast()
                    return
            if self.renderer.hit_test_drone_button(gl_mx, gl_my):
                self.renderer.toggle_global_drone_mode(self.camera)
                mode = "ON" if self.renderer.global_drone_mode else "OFF"
                notify(f"[App] Global View drone angle {mode}.")
                return
            if not self._check_control(ControlAction.MOUSE_PICK):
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

    def _chart_state(self) -> str:
        return composite_state(self)

    def _build_control_context(self) -> ControlContext:
        ref = self._calculated_reference_pose()
        at_true_view = (
            ref is not None
            and poses_match(self.camera.get_pose(), ref))
        return ControlContext(
            state=self._chart_state(),
            recorder_state=self.recorder.state.name,
            mode=self.mode,
            feature_phase=self._feature_phase,
            has_computed_pose=self.picker.computed_camera is not None,
            at_true_view=at_true_view,
            has_tracker_captures=bool(self.recorder.tracker_true_poses),
            has_feature_captures=bool(self.recorder.feature_true_poses),
            has_reference_views=self.feature_map.view_count > 0,
            show_diff=self.renderer.show_diff,
        )

    def _check_control(self, action: ControlAction, *, quiet: bool = False) -> bool:
        allowed, reason = evaluate_control(self._build_control_context(), action)
        if not allowed:
            if not quiet:
                notify(reason)
            return False
        return True

    def _handle_press(self, key: int, mods: int):
        if key == glfw.KEY_ESCAPE:
            glfw.set_window_should_close(self.window, True)
            return

        ctrl = bool(mods & glfw.MOD_CONTROL)

        if key == glfw.KEY_R:
            if ctrl:
                apply_transition(self, TransitionAction.CTRL_R)
            else:
                apply_transition(self, TransitionAction.R)

        elif key == glfw.KEY_B:
            if not self._check_control(ControlAction.BOOKMARK):
                return
            if self.recorder.state == RecorderState.RECORDING:
                self.recorder.bookmark(self.camera)
            elif self.recorder.state == RecorderState.IDLE:
                if self._feature_phase == FeaturePhase.RUN:
                    self._capture_feature_frame()
                elif self.mode == AppMode.TRACKERS:
                    self._capture_tracker_frame()

        elif key == glfw.KEY_I:
            apply_transition(self, TransitionAction.I)

        elif key == glfw.KEY_F:
            apply_transition(self, TransitionAction.F)

        elif key == glfw.KEY_V:
            if not self._check_control(ControlAction.REGISTER_VIEW):
                return
            if self._feature_phase == FeaturePhase.PRE:
                self._register_feature_view()

        elif key == glfw.KEY_ENTER:
            apply_transition(self, TransitionAction.ENTER)

        elif key == glfw.KEY_N:
            if not self._check_control(ControlAction.FEATURE_VIEW_STEP):
                return
            if self.recorder.state != RecorderState.PLAYBACK:
                stepped = False
                state = self._chart_state()
                if state == FEATURE_PRE_PICK:
                    stepped = self._step_feature_view(+1)
                elif state == FEATURE_RUN:
                    stepped = self.recorder.step_feature_forward(
                        self.camera, self.picker)
                elif state == TRACKERS:
                    stepped = self.recorder.step_tracker_forward(
                        self.camera, self.picker)
                if stepped:
                    if self._feature_phase == FeaturePhase.RUN:
                        self._feature_reviewing = True
                    elif state == TRACKERS:
                        self._show_tracker_markers = True

        elif key == glfw.KEY_M:
            if not self._check_control(ControlAction.FEATURE_VIEW_STEP):
                return
            if self.recorder.state != RecorderState.PLAYBACK:
                stepped = False
                state = self._chart_state()
                if state == FEATURE_PRE_PICK:
                    stepped = self._step_feature_view(-1)
                elif state == FEATURE_RUN:
                    stepped = self.recorder.step_feature_backward(
                        self.camera, self.picker)
                elif state == TRACKERS:
                    stepped = self.recorder.step_tracker_backward(
                        self.camera, self.picker)
                if stepped:
                    if self._feature_phase == FeaturePhase.RUN:
                        self._feature_reviewing = True
                    elif state == TRACKERS:
                        self._show_tracker_markers = True

        elif key == glfw.KEY_P:
            apply_transition(self, TransitionAction.P)

        elif key == glfw.KEY_C:
            if not self._check_control(ControlAction.COMPUTE):
                return
            _, _, vp_w, vp_h = self.renderer.camera_viewport
            self.picker.compute_pose(vp_w, vp_h)

        elif key == glfw.KEY_T:
            if not self._check_control(ControlAction.DIFF):
                return
            self.renderer.toggle_diff()

        elif key == glfw.KEY_O:
            self.renderer.toggle_crosshair()

        elif key == glfw.KEY_X:
            if not self._check_control(ControlAction.CLEAR_PICKS):
                return
            if self.recorder.state == RecorderState.PLAYBACK:
                self.picker.clear()
                self._picks_per_pose.pop(self.recorder.playback_index, None)
            else:
                self.picker.clear()
                self.feature_map.clear_pending()

        elif key == glfw.KEY_HOME:
            self.renderer.reset_global_view(
                self.terrain, self.recorder, self.camera)
            notify("[App] Global View reset to auto-fit.")

        elif self.recorder.state == RecorderState.PLAYBACK:
            if key in (glfw.KEY_RIGHT, glfw.KEY_PAGE_UP,
                       glfw.KEY_LEFT, glfw.KEY_PAGE_DOWN):
                if not self._check_control(ControlAction.POSE_STEP):
                    return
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
        self.renderer.set_diff(False)
        self.picker.restore(None, quiet=True)
        self._show_tracker_markers = False
        self.mode = AppMode.NAVIGATE

    def _enter_feature_run(self) -> bool:
        if self.feature_map.landmark_count < 4:
            notify(f"[App] Need ≥4 landmarks, have {self.feature_map.landmark_count}.")
            return False
        self._save_feature_db()
        self._feature_phase = FeaturePhase.RUN
        notify("[App] Feature Mode RUN — alternate lighting; B: capture pose.")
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
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        return os.path.join(root, "data", "feature_maps", f"{map_id}.json")

    def _save_feature_db(self):
        if self._feature_phase == FeaturePhase.OFF or not self._feature_db_dirty:
            return
        path = self._feature_db_path()
        if self._feature_db_load_refused and os.path.exists(path):
            backup = self._backup_path(path)
            try:
                os.replace(path, backup)
            except OSError as exc:
                notify(f"[App] Not saving: could not back up old map ({exc}).")
                return
            notify(f"[App] Unreadable map kept as {backup}.")
        self._feature_db_load_refused = False
        if self.feature_map.save_to_json(
                path, self._terrain_meta(), self.terrain.heightmap_path):
            self._feature_db_dirty = False

    @staticmethod
    def _backup_path(path: str) -> str:
        """First unused ``<name>.bak.json`` / ``<name>.bakN.json``."""
        stem = os.path.splitext(path)[0]
        backup, n = f"{stem}.bak.json", 1
        while os.path.exists(backup):
            n += 1
            backup = f"{stem}.bak{n}.json"
        return backup

    def _load_feature_db_on_pre(self):
        path = self._feature_db_path()
        loaded = self.feature_map.load_from_json(
            path, self._terrain_meta(), self.terrain.heightmap_path)
        self._feature_db_load_refused = not loaded and os.path.isfile(path)
        if not loaded:
            return
        self._feature_db_dirty = False

        self._feature_resumed = True
        pose = self.camera.get_pose()
        matched = self.feature_map.find_view_at_pose(pose)
        if matched is not None:
            self.feature_map.activate_view(matched.view_index)
            self.feature_map.sync_picks_to_picker(self.picker)
            self._show_tracker_markers = True
        elif self.feature_map.active_view_index >= 0:
            self.feature_map.activate_view(self.feature_map.active_view_index)

    def _open_feature_view(self, index: int) -> bool:
        """Move camera to reference view index, recompute keypoints, show saved picks."""
        views = self.feature_map.reference_views
        if not views:
            notify("[App] No saved reference views — press V to register one.")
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
        self.feature_map.sync_picks_to_picker(self.picker)
        self._show_tracker_markers = True
        if self.mode == AppMode.PICK:
            self.picker.true_camera = Camera()
            self.picker.true_camera.set_pose(self.camera.get_pose())
        notify(f"[App] Reference view {index + 1}/{len(views)} "
              f"({len(view.picks)} pick(s)).")
        return True

    def _step_feature_view(self, delta: int) -> bool:
        views = self.feature_map.reference_views
        if not views:
            notify("[App] No saved reference views — press V to register one.")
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
            notify("[App] Exit pick mode before registering a view.")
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
        self.feature_map.sync_picks_to_picker(self.picker)
        self._show_tracker_markers = True

    def _calculated_reference_pose(self) -> dict | None:
        if (self.recorder.state == RecorderState.PLAYBACK
                and self.recorder.poses):
            return self.recorder.poses[self.recorder.playback_index]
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

    def _handle_held_keys(self):
        if not self._check_control(ControlAction.MOVEMENT, quiet=True):
            return
        if self.renderer.show_diff:
            return

        p = self._pressed
        movement_keys = (
            glfw.KEY_PAGE_UP, glfw.KEY_PAGE_DOWN,
            glfw.KEY_LEFT, glfw.KEY_RIGHT,
            glfw.KEY_UP, glfw.KEY_DOWN,
            glfw.KEY_A, glfw.KEY_D,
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
        if glfw.KEY_A in p: self.camera.strafe_left()
        if glfw.KEY_D in p: self.camera.strafe_right()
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
            notify(f"[App] Only {n} sphere(s) visible; need ≥4 for PnP.")
            return

        self.picker.true_camera = Camera()
        self.picker.true_camera.set_pose(true_pose)
        computed = self.picker.compute_pose(vp_w, vp_h)
        if computed is None:
            notify("[App] Tracker capture failed — pose not saved.")
            return

        self.recorder.bookmark_tracker_pair(
            true_pose, computed.get_pose(), self.picker.snapshot(vp_w, vp_h))
        self._show_tracker_markers = True

    def _capture_feature_frame(self):
        if self.mode == AppMode.PICK:
            notify("[App] Exit pick mode before feature capture.")
            return

        if self.feature_map.landmark_count < 4:
            notify(f"[App] Need ≥4 landmarks, have {self.feature_map.landmark_count}.")
            return

        vp_x, vp_y, vp_w, vp_h = self.renderer.camera_viewport
        true_pose = self.camera.get_pose()

        rgb = self.renderer.grab_camera_view(
            self.terrain, self.camera,
            vp_x, vp_y, vp_w, vp_h,
            sphere_trackers=self.sphere_trackers,
            use_alt_lighting=self._feature_run_alt_lighting(),
        )

        kps, desc = feature_matcher.detect_and_compute(
            self.feature_map.detector, rgb)
        correspondences = self.feature_map.match_view(kps, desc)

        if len(correspondences) < 4:
            correspondences = self.feature_map.match_view(kps, desc, ratio=0.9)
            if len(correspondences) >= 4:
                notify("[App] Feature match recovered with relaxed ratio test.")

        if len(correspondences) < 4:
            notify(f"[App] Only {len(correspondences)} match(es); need ≥4 for PnP.")
            return

        self.picker.set_correspondences(
            correspondences, viewport_w=vp_w, viewport_h=vp_h)
        self.picker.true_camera = Camera()
        self.picker.true_camera.set_pose(true_pose)
        computed = self.picker.compute_pose(
            vp_w, vp_h, min_inliers=FEATURE_MIN_INLIERS)
        if computed is None:
            self.picker.restore(None, quiet=True)
            notify(f"[App] Capture rejected: fewer than {FEATURE_MIN_INLIERS} "
                   f"matches agree on a pose, so nothing was saved. "
                   f"Move closer to a mapped view.")
            return

        computed_pose = computed.get_pose()
        true_pos = true_pose["position"]
        comp_pos = computed_pose["position"]
        err = np.linalg.norm(true_pos - comp_pos)
        notify(f"[App] True position:     {true_pos.round(4)}")
        notify(f"[App] Computed position: {comp_pos.round(4)}")
        notify(f"[App] Position error:    {err:.4f}")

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
                notify("[App] Register a reference view with V first.")
                return
            if not view.keypoints:
                notify("[App] No keypoints on active view — press V to register.")
                return
            cv_y = float(cvh - 1 - local_y)
            # Keypoints may predate a window resize: search in their frame.
            click = feature_matcher.remap_pt2d(
                (local_x, cv_y), (cvw, cvh), view.kp_viewport)
            kp_idx, pt = feature_matcher.snap_to_nearest_keypoint(
                float(click[0]), float(click[1]), view.keypoints)
            if kp_idx is None:
                notify("[App] No keypoint near click — try closer to a dot.")
                return
            if not self.feature_map.set_pending_keypoint(kp_idx):
                self.picker.clear_pending_pt2d()
                return
            self.picker.set_pending_pt2d(
                feature_matcher.remap_pt2d(pt, view.kp_viewport, (cvw, cvh)),
                cvw, cvh)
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
            notify("[App] No terrain under cursor in Global View.")
            return

        pt3d = self.terrain.get_face_center(face_idx)
        lm = self.feature_map.add_landmark(pt3d)
        if lm is None:
            return

        self.feature_map.sync_picks_to_picker(self.picker)
        self._show_tracker_markers = True
        self._feature_db_dirty = True
        self._save_feature_db()

    def update(self):
        if self._scroll_pending != 0.0:
            self.renderer.zoom_global_at(
                self._scroll_gl_mx, self._scroll_gl_my, self._scroll_pending,
                camera=self.camera)
            self._scroll_pending = 0.0
        # Clearing picks or stepping poses can remove what the diff compares.
        if self.renderer.show_diff and self.picker.computed_camera is None:
            self.renderer.set_diff(False)
        self._handle_held_keys()
        if self.renderer.check_exit_drone_on_move(self.camera):
            notify("[App] Global View drone angle OFF (drone moved).")
        toast = current_message()
        if toast:
            fb_w, fb_h = glfw.get_framebuffer_size(self.window)
            if fb_w > 0 and fb_h > 0:
                if glfw.get_window_attrib(self.window, glfw.FOCUSED):
                    mx, my = glfw.get_cursor_pos(self.window)
                    gl_mx, gl_my = self._cursor_to_gl(mx, my)
                    if self.renderer.hit_test_toast(gl_mx, gl_my, toast, fb_w, fb_h):
                        pause_toast()
                    else:
                        resume_toast()
                else:
                    set_focus_pause(True)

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
            if view is not None and self.mode == AppMode.PICK:
                ref_kps = view.keypoints
                ref_kp_vp = view.kp_viewport

        state = {
            "mode":         self.mode,
            "chart_state":  composite_state(self),
            "picks":        len(self.picker.picks),
            "pending_2d":   self.picker.pending_pt2d is not None,
            "record_state": self.recorder.state.name,
            "cam_pos":      self.camera.position,
            "show_tracker_markers": self._show_tracker_markers,
            "feature_phase": feat_label,
            "feature_phase_id": self._feature_phase,
            "feature_run_lighting": self._feature_run_alt_lighting(),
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

        state["toast_message"] = current_message()

        self.renderer.render_global(
            self.terrain, self.camera,
            self.recorder, self.picker, state,
            self.sphere_trackers)

        self.renderer.render_camera_view(
            self.terrain, self.camera,
            self.picker, state,
            self.sphere_trackers)

        self.renderer.render_hud(state)
