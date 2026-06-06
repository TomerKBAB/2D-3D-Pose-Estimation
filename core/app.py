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

Movement keys are disabled in PLAYBACK and PICK.
"""

import os
import numpy as np
import glfw  # pyright: ignore[reportMissingImports]
from OpenGL.GL import *

from core.camera   import Camera
from core.terrain  import Terrain
from core.recorder import Recorder, RecorderState
from picking.picker import Picker
from ui.renderer    import Renderer


class AppMode:
    NAVIGATE = "NAVIGATE"
    PLAYBACK = "PLAYBACK"
    PICK     = "PICK"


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

        # Initial GL state
        glClearColor(0.12, 0.14, 0.18, 1.0)
        glEnable(GL_DEPTH_TEST)
        glDepthFunc(GL_LEQUAL)

        # Key-repeat tracking
        self._pressed: set[int] = set()

        # Per-playback-pose pick snapshots (session-only)
        self._picks_per_pose: dict[int, dict] = {}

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

        # B key: bookmark pose (only in RECORDING state)
        elif key == glfw.KEY_B:
            self.recorder.bookmark(self.camera)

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

        # T key: toggle diff overlay
        elif key == glfw.KEY_T:
            self.renderer.toggle_diff()

        # O key: toggle camera-view crosshair
        elif key == glfw.KEY_O:
            self.renderer.toggle_crosshair()

        # X key: clear picks
        elif key == glfw.KEY_X:
            if self.recorder.state == RecorderState.PLAYBACK:
                self.picker.clear()
                self._picks_per_pose.pop(self.recorder.playback_index, None)
            else:
                self.picker.clear()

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

    # continuous movement (per-frame, respects key-repeat)

    def _handle_held_keys(self):
        if self.mode in (AppMode.PLAYBACK, AppMode.PICK):
            return   # arrow keys have different meanings; block movement

        p = self._pressed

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
        }
        if self.recorder.state == RecorderState.PLAYBACK and self.recorder.poses:
            idx = self.recorder.playback_index
            state["playback_pose"] = f"{idx + 1}/{len(self.recorder.poses)}"

        self.renderer.render_global(
            self.terrain, self.camera,
            self.recorder, self.picker, state)

        self.renderer.render_camera_view(
            self.terrain, self.camera,
            self.picker, state)

        self.renderer.render_hud(state)
