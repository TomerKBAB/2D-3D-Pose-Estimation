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

    @property
    def playback_index(self) -> int:
        return self._playback_index

    # state transitions

    def toggle_record(self):
        if self.state == RecorderState.RECORDING:
            self.state = RecorderState.IDLE
            print(f"[Recorder] Stopped. {len(self.poses)} pose(s) saved.")
        else:
            self.state = RecorderState.RECORDING
            print("[Recorder] Recording started. Press B to bookmark a pose.")

    def enter_playback(self):
        if not self.poses:
            print("[Recorder] No poses to play back.")
            return
        self.state = RecorderState.PLAYBACK
        self._playback_index = 0
        print(f"[Recorder] Playback mode. {len(self.poses)} pose(s).")

    def exit_playback(self):
        self.state = RecorderState.IDLE
        print("[Recorder] Playback stopped.")

    # recording

    def bookmark(self, camera):
        """Save the camera's current pose."""
        if self.state != RecorderState.RECORDING:
            return
        pose = camera.get_pose()
        self.poses.append(pose)
        print(f"[Recorder] Pose {len(self.poses)} saved: "
              f"pos={pose['position'].round(2)}")

    # playback

    def step_forward(self, camera) -> bool:
        """Load next pose into camera. Returns False when at end."""
        if not self.poses:
            return False
        self._playback_index = min(self._playback_index + 1, len(self.poses) - 1)
        camera.set_pose(self.poses[self._playback_index])
        print(f"[Recorder] Playback pose {self._playback_index+1}/{len(self.poses)}")
        return True

    def step_backward(self, camera) -> bool:
        if not self.poses:
            return False
        self._playback_index = max(self._playback_index - 1, 0)
        camera.set_pose(self.poses[self._playback_index])
        print(f"[Recorder] Playback pose {self._playback_index+1}/{len(self.poses)}")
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
        """
        if not self.poses:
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
