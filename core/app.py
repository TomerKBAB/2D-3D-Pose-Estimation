'''
Top-level application controller.

  • Owns the Camera, Terrain, Recorder, Picker, and Renderer.
  • Routes GLFW keyboard / mouse events to the appropriate subsystem.
  • Drives the update / render loop.
'''
import os
import numpy as np
import glfw  # pyright: ignore[reportMissingImports]
from OpenGL.GL import *
import cv2  # New import for solvePnPRansac
from core.camera   import Camera
from core.terrain  import Terrain
from core.recorder import Recorder, RecorderState
from picking.picker import Picker
from ui.renderer    import Renderer


class AppMode:
    NAVIGATE = "NAVIGATE"
    PLAYBACK = "PLAYBACK"
    PICK     = "PICK"
    TRACKERS = "TRACKERS"  # NEW mode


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
        # give renderer a back‑reference so it can access tracker data
        self.renderer._app_ref = self

        # Tracker‑specific state
        self.tracker_points_world: list[np.ndarray] = self._generate_tracker_points()
        self.tracker_poses: list[dict] = []   # stored computed poses
        self.tracker_index: int = -1          # current frame for N/M playback

        # Initial GL state
        glClearColor(0.12, 0.14, 0.18, 1.0)
        glEnable(GL_DEPTH_TEST)
        glDepthFunc(GL_LEQUAL)

        # Key‑repeat tracking
        self._pressed: set[int] = set()

    # ---------------------------------------------------------------------
    # Helper to generate a deterministic set of tracker world positions.
    # ---------------------------------------------------------------------
    def _generate_tracker_points(self) -> list[np.ndarray]:
        """Sample a few terrain vertices to serve as visual trackers.
        The points are evenly spaced across the terrain grid (corners + centre).
        """
        w, d = self.terrain.width, self.terrain.depth
        xs = [0, w // 2, w - 1]
        zs = [0, d // 2, d - 1]
        pts = []
        for ix in xs:
            for iz in zs:
                pts.append(self.terrain.get_vertex_at_grid(iz, ix).copy())
        return pts

    # ---------------------------------------------------------------------
    # GLFW callbacks
    # ---------------------------------------------------------------------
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

    # ---------------------------------------------------------------------
    # Key dispatch
    # ---------------------------------------------------------------------
    def _handle_press(self, key: int, mods: int):
        # ESC always quits
        if key == glfw.KEY_ESCAPE:
            glfw.set_window_should_close(self.window, True)
            return

        ctrl = bool(mods & glfw.MOD_CONTROL)

        # R key – record / playback toggle
        if key == glfw.KEY_R:
            if ctrl:
                # Ctrl+R → enter/exit playback
                if self.recorder.state == RecorderState.PLAYBACK:
                    self.recorder.exit_playback()
                    self.mode = AppMode.NAVIGATE
                else:
                    self.recorder.enter_playback()
                    if self.recorder.state == RecorderState.PLAYBACK:
                        self.mode = AppMode.PLAYBACK
                        # Load first pose
                        if self.recorder.poses:
                            self.camera.set_pose(self.recorder.poses[0])
            else:
                self.recorder.toggle_record()
                if self.recorder.state == RecorderState.IDLE:
                    if self.mode == AppMode.NAVIGATE:
                        pass   # just stopped recording
                else:
                    self.mode = AppMode.NAVIGATE  # stay in navigate while recording

        # B key – bookmark or auto‑track depending on mode
        elif key == glfw.KEY_B:
            if self.mode == AppMode.TRACKERS:
                self._record_tracker_frame()
            else:
                self.recorder.bookmark(self.camera)

        # P key – toggle pick mode
        elif key == glfw.KEY_P:
            if self.mode == AppMode.PICK:
                self.mode = AppMode.NAVIGATE
                print("[App] Pick mode OFF")
            else:
                self.mode = AppMode.PICK
                # Save the current camera as the 'true' camera for comparison
                self.picker.true_camera = Camera()
                self.picker.true_camera.set_pose(self.camera.get_pose())
                print("[App] Pick mode ON — click terrain in Camera View.")

        # C key – compute pose from manual picks
        elif key == glfw.KEY_C:
            _, _, vp_w, vp_h = self.renderer.camera_viewport
            self.picker.compute_pose(vp_w, vp_h)

        # T key – toggle diff overlay (unchanged)
        elif key == glfw.KEY_T:
            self.renderer.toggle_diff()

        # G key – toggle TRACKERS mode (new)
        elif key == glfw.KEY_G:
            if self.mode == AppMode.TRACKERS:
                self.mode = AppMode.NAVIGATE
                print("[App] Trackers mode OFF")
            else:
                self.mode = AppMode.TRACKERS
                # Capture true camera for comparison glyphs
                self.picker.true_camera = Camera()
                self.picker.true_camera.set_pose(self.camera.get_pose())
                print("[App] Trackers mode ON")

        # O key – toggle camera‑view crosshair
        elif key == glfw.KEY_O:
            self.renderer.toggle_crosshair()

        # X key – clear picks
        elif key == glfw.KEY_X:
            self.picker.clear()

        # Arrow/page keys in PLAYBACK mode
        elif self.mode == AppMode.PLAYBACK:
            if key == glfw.KEY_RIGHT or key == glfw.KEY_PAGE_UP:
                self.recorder.step_forward(self.camera)
            elif key == glfw.KEY_LEFT or key == glfw.KEY_PAGE_DOWN:
                self.recorder.step_backward(self.camera)

        # TRACKERS mode specific keys (N/M for timestep playback)
        elif self.mode == AppMode.TRACKERS:
            if key == glfw.KEY_N:
                self.tracker_step_forward()
            elif key == glfw.KEY_M:
                self.tracker_step_backward()

    # ---------------------------------------------------------------------
    # Continuous movement (per‑frame)
    # ---------------------------------------------------------------------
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

    # ---------------------------------------------------------------------
    # Picking
    # ---------------------------------------------------------------------
    def _do_pick(self):
        mx, my = glfw.get_cursor_pos(self.window)
        mx, my = int(mx), int(my)

        # GL y‑coordinate is inverted vs GLFW cursor position
        gl_mx = mx
        gl_my = self.win_h - 1 - my

        vx, vy, vw, vh = self.renderer.camera_viewport
        self.picker.pick(
            mouse_x=gl_mx, mouse_y=gl_my,
            viewport_x=vx, viewport_y=vy,
            viewport_w=vw, viewport_h=vh,
            terrain=self.terrain,
            camera=self.camera,
        )

    # ---------------------------------------------------------------------
    # Tracker‑mode frame management (N / M keys)
    # ---------------------------------------------------------------------
    def tracker_step_forward(self):
        if not self.tracker_poses:
            return
        self.tracker_index = min(self.tracker_index + 1, len(self.tracker_poses) - 1)
        self.camera.set_pose(self.tracker_poses[self.tracker_index])
        print(f"[App] Tracker frame {self.tracker_index + 1}/{len(self.tracker_poses)}")

    def tracker_step_backward(self):
        if not self.tracker_poses:
            return
        self.tracker_index = max(self.tracker_index - 1, 0)
        self.camera.set_pose(self.tracker_poses[self.tracker_index])
        print(f"[App] Tracker frame {self.tracker_index + 1}/{len(self.tracker_poses)}")

    # ---------------------------------------------------------------------
    # Core auto‑tracking logic (executed when B is pressed in TRACKERS mode)
    # ---------------------------------------------------------------------
    def _record_tracker_frame(self):
        """Compute camera pose from automatically visible trackers.
        Steps:
          1️⃣  Frustum culling – keep only trackers with negative Z in view space.
          2️⃣  Project those world points to OpenCV pixel coords (see math table).
          3️⃣  Run cv2.solvePnPRansac.
          4️⃣  Store the resulting pose for later playback (N / M).
        """
        if self.mode != AppMode.TRACKERS:
            return

        # ---------- 1️⃣  Frustum culling ----------
        visible_pts_world = []
        view_mat = self.camera.get_view_matrix()
        for pt in self.tracker_points_world:
            cam_space = view_mat @ np.append(pt, 1.0)
            if cam_space[2] < 0:  # point is in front of the camera
                visible_pts_world.append(pt)
        if len(visible_pts_world) < 4:
            print("[App] Not enough visible trackers for PnP (need ≥4).")
            return

        # ---------- 2️⃣  Projection to 2‑D (OpenCV) ----------
        obj_pts = []
        img_pts = []
        vp_x, vp_y, vp_w, vp_h = self.renderer.camera_viewport
        
        # OpenGL uses normalized focal length (1 / tan(fov/2))
        f_gl = 1.0 / np.tan(np.radians(self.picker.fov_deg / 2.0))
        # OpenCV uses focal length in pixels
        f_px = (vp_h / 2.0) * f_gl
        
        aspect = vp_w / max(vp_h, 1)
        proj = np.array([
            [f_gl / aspect, 0, 0, 0],
            [0, f_gl, 0, 0],
            [0, 0, -(1000.0 + 0.05) / (1000.0 - 0.05), -(2 * 1000.0 * 0.05) / (1000.0 - 0.05)],
            [0, 0, -1, 0]
        ], dtype=np.float64)
        view = view_mat
        for pt in visible_pts_world:
            Xh = np.append(pt, 1.0)
            cam_h = view @ Xh
            clip = proj @ cam_h
            ndc = clip[:3] / clip[3]
            
            # Convert NDC to camera viewport local coordinates
            img_x = (ndc[0] + 1.0) * 0.5 * vp_w
            v_viewport = (ndc[1] + 1.0) * 0.5 * vp_h
            img_y = vp_h - v_viewport  # flip Y for OpenCV
            
            # Optional: strict culling to only use truly visible points
            if 0 <= img_x <= vp_w and 0 <= img_y <= vp_h:
                obj_pts.append(pt)
                img_pts.append([img_x, img_y])

        if len(obj_pts) < 4:
            print(f"[App] Not enough strictly visible trackers for PnP (found {len(obj_pts)}, need ≥4).")
            return

        obj_np = np.asarray(obj_pts, dtype=np.float64).reshape(-1, 1, 3)
        img_np = np.asarray(img_pts, dtype=np.float64).reshape(-1, 1, 2)

        # ---------- 3️⃣  Solve PnP ----------
        K = np.array([[f_px, 0, vp_w / 2.0],
                      [0, f_px, vp_h / 2.0],
                      [0, 0, 1.0]], dtype=np.float64)
        dist = np.zeros((4, 1), dtype=np.float64)
        success, rvec, tvec, _ = cv2.solvePnPRansac(
            obj_np, img_np, K, dist,
            iterationsCount=200,
            reprojectionError=8.0,
            confidence=0.99
        )
        if not success:
            print("[App] solvePnPRansac failed on tracker points.")
            return

        # ---------- 4️⃣  Store computed pose ----------
        cam_est = Camera()
        cam_est.set_from_rvec_tvec(rvec, tvec)
        self.picker.computed_camera = cam_est
        self.tracker_poses.append(cam_est.get_pose())
        self.tracker_index = len(self.tracker_poses) - 1
        print(f"[App] Tracker pose computed and stored (frame {self.tracker_index + 1})")

    # ---------------------------------------------------------------------
    # Update & render loop
    # ---------------------------------------------------------------------
    def update(self):
        self._handle_held_keys()

    def render(self):
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)

        state = {
            "mode":         self.mode,
            "picks":        len(self.picker.picks),
            "record_state": self.recorder.state.name,
            "cam_pos":      self.camera.position,
        }

        self.renderer.render_global(
            self.terrain, self.camera,
            self.recorder, self.picker, state)

        self.renderer.render_camera_view(
            self.terrain, self.camera,
            self.picker, state)

        self.renderer.render_hud(state)
