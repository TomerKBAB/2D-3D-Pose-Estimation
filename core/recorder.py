"""
Manages camera pose recording, bookmarking, and playback.

States
------
  IDLE      – normal navigation, no recording
  RECORDING – 'R' toggled on; 'B' saves pose snapshots
  PLAYBACK  – Ctrl+R entered; arrow keys step through saved poses
"""

from enum import Enum, auto
import numpy as np
from OpenGL.GL import *
from OpenGL.GLU import *

from picking.picker import Picker
from utils.user_messages import notify


class RecorderState(Enum):
    IDLE      = auto()
    RECORDING = auto()
    PLAYBACK  = auto()


class Recorder:
    """
    Records and plays back a sequence of camera poses.

    Each pose is a dict with keys ``position`` and ``orientation``
    as produced by ``Camera.get_pose()``.
    """

    def __init__(self):
        self.poses: list[dict] = []
        self.state: RecorderState = RecorderState.IDLE
        self._playback_index: int = 0

        # Trackers mode: parallel true/computed pose sequences
        self.tracker_true_poses: list[dict] = []
        self.tracker_computed_poses: list[dict] = []
        self.tracker_snapshots: list[dict] = []
        self._tracker_index: int = 0

        # Feature matching mode: parallel true/computed pose sequences
        self.feature_true_poses: list[dict] = []
        self.feature_computed_poses: list[dict] = []
        self.feature_snapshots: list[dict] = []
        self._feature_index: int = 0

        self._path_quadric = None

    @property
    def playback_index(self) -> int:
        return self._playback_index

    @property
    def tracker_index(self) -> int:
        return self._tracker_index

    @property
    def feature_index(self) -> int:
        return self._feature_index

    # state transitions

    def start_recording(self):
        """IDLE → RECORDING."""
        if self.state == RecorderState.PLAYBACK:
            notify("[Recorder] Exit playback before recording.")
            return
        if self.state == RecorderState.RECORDING:
            return
        self.state = RecorderState.RECORDING
        notify("[Recorder] Recording started. Press B to bookmark a pose.")

    def stop_recording(self):
        """RECORDING → IDLE."""
        if self.state != RecorderState.RECORDING:
            return
        self.state = RecorderState.IDLE
        notify(f"[Recorder] Stopped. {len(self.poses)} pose(s) saved.")

    def toggle_record(self):
        """Legacy toggle — prefer start_recording / stop_recording."""
        if self.state == RecorderState.RECORDING:
            self.stop_recording()
        elif self.state == RecorderState.IDLE:
            self.start_recording()
        else:
            notify("[Recorder] Cannot toggle record while in playback.")

    def enter_playback(self):
        if self.state == RecorderState.PLAYBACK:
            return
        if self.state != RecorderState.RECORDING:
            notify("[Recorder] Start recording (R) before playback (Ctrl+R).")
            return
        if not self.poses:
            notify("[Recorder] No poses to play back.")
            return
        self.state = RecorderState.PLAYBACK
        self._playback_index = 0
        notify(f"[Recorder] Playback mode. {len(self.poses)} pose(s).")

    def exit_playback(self):
        self.state = RecorderState.IDLE
        notify("[Recorder] Playback stopped.")

    # recording

    def bookmark(self, camera):
        """Save the camera's current pose."""
        if self.state != RecorderState.RECORDING:
            return
        pose = camera.get_pose()
        self.poses.append(pose)
        notify(f"[Recorder] Pose {len(self.poses)} saved: "
              f"pos={pose['position'].round(2)}")

    # trackers mode

    def bookmark_tracker_pair(self, true_pose: dict, computed_pose: dict,
                              snapshot: dict):
        """Store a true/computed pose pair from automatic tracker capture."""
        self.tracker_true_poses.append(true_pose)
        self.tracker_computed_poses.append(computed_pose)
        self.tracker_snapshots.append(snapshot)
        self._tracker_index = len(self.tracker_true_poses) - 1
        n = len(self.tracker_true_poses)
        notify(f"[Recorder] Tracker capture {n} saved "
              f"(true + computed pose).")

    def step_tracker_forward(self, camera, picker) -> bool:
        """Step to next tracker timestep (N key)."""
        if not self.tracker_true_poses:
            return False
        self._tracker_index = min(
            self._tracker_index + 1, len(self.tracker_true_poses) - 1)
        self._load_tracker_step(camera, picker)
        return True

    def step_tracker_backward(self, camera, picker) -> bool:
        """Step to previous tracker timestep (M key)."""
        if not self.tracker_true_poses:
            return False
        self._tracker_index = max(self._tracker_index - 1, 0)
        self._load_tracker_step(camera, picker)
        return True

    def _load_tracker_step(self, camera, picker):
        idx = self._tracker_index
        camera.set_pose(self.tracker_true_poses[idx])
        picker.restore(self.tracker_snapshots[idx], quiet=True)
        n = len(self.tracker_true_poses)
        notify(f"[Recorder] Tracker step {idx + 1}/{n}")

    # feature matching mode

    def bookmark_feature_pair(self, true_pose: dict, computed_pose: dict,
                              snapshot: dict):
        """Store a true/computed pose pair from feature matching capture."""
        self.feature_true_poses.append(true_pose)
        self.feature_computed_poses.append(computed_pose)
        self.feature_snapshots.append(snapshot)
        self._feature_index = len(self.feature_true_poses) - 1
        n = len(self.feature_true_poses)
        notify(f"[Recorder] Feature capture {n} saved "
              f"(true + computed pose).")

    def clear_feature_captures(self):
        self.feature_true_poses.clear()
        self.feature_computed_poses.clear()
        self.feature_snapshots.clear()
        self._feature_index = 0

    def step_feature_forward(self, camera, picker) -> bool:
        if not self.feature_true_poses:
            return False
        self._feature_index = min(
            self._feature_index + 1, len(self.feature_true_poses) - 1)
        self._load_feature_step(camera, picker)
        return True

    def step_feature_backward(self, camera, picker) -> bool:
        if not self.feature_true_poses:
            return False
        self._feature_index = max(self._feature_index - 1, 0)
        self._load_feature_step(camera, picker)
        return True

    def _load_feature_step(self, camera, picker):
        idx = self._feature_index
        camera.set_pose(self.feature_true_poses[idx])
        picker.restore(self.feature_snapshots[idx], quiet=True)
        n = len(self.feature_true_poses)
        notify(f"[Recorder] Feature step {idx + 1}/{n}")

    # playback

    def step_forward(self, camera) -> bool:
        """Load next pose into camera. Returns False when at end."""
        if not self.poses:
            return False
        self._playback_index = min(self._playback_index + 1, len(self.poses) - 1)
        camera.set_pose(self.poses[self._playback_index])
        notify(f"[Recorder] Playback pose {self._playback_index+1}/{len(self.poses)}")
        return True

    def step_backward(self, camera) -> bool:
        if not self.poses:
            return False
        self._playback_index = max(self._playback_index - 1, 0)
        camera.set_pose(self.poses[self._playback_index])
        notify(f"[Recorder] Playback pose {self._playback_index+1}/{len(self.poses)}")
        return True

    def get_current_pose(self) -> dict | None:
        if not self.poses:
            return None
        return self.poses[self._playback_index]

    # rendering path markers

    def draw_path(self):
        """
        Draw the recorded path in the Global View:
          • Small yellow spheres at each saved position.
          • Green line connecting consecutive poses.

        Visible only while recording or in playback; poses stay saved in IDLE.
        """
        if not self.poses:
            return
        if self.state not in (RecorderState.RECORDING, RecorderState.PLAYBACK):
            return

        positions = np.array([p["position"] for p in self.poses],
                             dtype=np.float32)

        # Line strip
        glColor3f(0.2, 0.8, 0.2)
        glLineWidth(2.0)
        glBegin(GL_LINE_STRIP)
        for pos in positions:
            glVertex3fv(pos)
        glEnd()
        glLineWidth(1.0)

        # Sphere markers (approximated as cross billboards for simplicity)
        glPointSize(8.0)
        glColor3f(1.0, 1.0, 0.0)
        glBegin(GL_POINTS)
        for pos in positions:
            glVertex3fv(pos)
        glEnd()
        glPointSize(1.0)

        # Highlight current playback position
        if self.state == RecorderState.PLAYBACK and self.poses:
            pos = self.poses[self._playback_index]["position"]
            glPointSize(14.0)
            glColor3f(1.0, 0.3, 0.0)
            glBegin(GL_POINTS)
            glVertex3fv(pos.astype(np.float32))
            glEnd()
            glPointSize(1.0)

    def draw_tracker_paths(self):
        """
        Draw true (green) and computed (orange) tracker fly-through paths
        with waypoint spheres and camera frustums at each capture.
        """
        if not self.tracker_true_poses:
            return

        if self._path_quadric is None:
            self._path_quadric = gluNewQuadric()

        true_color = (0.15, 0.85, 0.2)
        comp_color = (1.0, 0.45, 0.1)
        waypoint_r = 0.12
        idx = self._tracker_index

        glDisable(GL_LIGHTING)

        # Polylines
        glColor3f(*true_color)
        glLineWidth(2.5)
        glBegin(GL_LINE_STRIP)
        for pose in self.tracker_true_poses:
            glVertex3fv(pose["position"].astype(np.float32))
        glEnd()

        glColor3f(*comp_color)
        glBegin(GL_LINE_STRIP)
        for pose in self.tracker_computed_poses:
            glVertex3fv(pose["position"].astype(np.float32))
        glEnd()
        glLineWidth(1.0)

        # Waypoint spheres + frustums at each capture
        for i, (true_pose, comp_pose) in enumerate(
                zip(self.tracker_true_poses, self.tracker_computed_poses)):
            highlight = (i == idx)
            lw = 3.5 if highlight else 1.5

            pos = true_pose["position"]
            glPushMatrix()
            glTranslatef(float(pos[0]), float(pos[1]), float(pos[2]))
            glColor3f(*true_color)
            gluSphere(self._path_quadric, waypoint_r, 10, 10)
            glPopMatrix()
            Picker.draw_camera_glyph_from_pose(
                true_pose, true_color, line_width=lw)

            pos = comp_pose["position"]
            glPushMatrix()
            glTranslatef(float(pos[0]), float(pos[1]), float(pos[2]))
            glColor3f(*comp_color)
            gluSphere(self._path_quadric, waypoint_r, 10, 10)
            glPopMatrix()
            Picker.draw_camera_glyph_from_pose(
                comp_pose, comp_color, line_width=lw)

    def draw_feature_paths(self):
        """Draw true/computed feature-matching fly-through paths."""
        if not self.feature_true_poses:
            return

        if self._path_quadric is None:
            self._path_quadric = gluNewQuadric()

        true_color = (0.15, 0.85, 0.2)
        comp_color = (1.0, 0.45, 0.1)
        waypoint_r = 0.12
        idx = self._feature_index

        glDisable(GL_LIGHTING)

        glColor3f(*true_color)
        glLineWidth(2.5)
        glBegin(GL_LINE_STRIP)
        for pose in self.feature_true_poses:
            glVertex3fv(pose["position"].astype(np.float32))
        glEnd()

        glColor3f(*comp_color)
        glBegin(GL_LINE_STRIP)
        for pose in self.feature_computed_poses:
            glVertex3fv(pose["position"].astype(np.float32))
        glEnd()
        glLineWidth(1.0)

        for i, (true_pose, comp_pose) in enumerate(
                zip(self.feature_true_poses, self.feature_computed_poses)):
            highlight = (i == idx)
            lw = 3.5 if highlight else 1.5

            pos = true_pose["position"]
            glPushMatrix()
            glTranslatef(float(pos[0]), float(pos[1]), float(pos[2]))
            glColor3f(*true_color)
            gluSphere(self._path_quadric, waypoint_r, 10, 10)
            glPopMatrix()
            Picker.draw_camera_glyph_from_pose(
                true_pose, true_color, line_width=lw)

            pos = comp_pose["position"]
            glPushMatrix()
            glTranslatef(float(pos[0]), float(pos[1]), float(pos[2]))
            glColor3f(*comp_color)
            gluSphere(self._path_quadric, waypoint_r, 10, 10)
            glPopMatrix()
            Picker.draw_camera_glyph_from_pose(
                comp_pose, comp_color, line_width=lw)
