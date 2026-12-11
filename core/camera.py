"""
Full 6-Degrees-of-Freedom camera implemented with a 4×4 view matrix.
Position and orientation are stored separately so pose bookmarking is
straightforward.

Coordinate convention
---------------------
  Right-handed, Y-up.
  Positive Z  → out of screen (toward viewer).
  Positive X  → right.
  Positive Y  → up.
"""

import math
import numpy as np
from OpenGL.GL import *
from OpenGL.GLU import *


# tiny quaternion helpers (avoids scipy dependency)

def _quat_from_axis_angle(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    """Return unit quaternion [x, y, z, w]."""
    ax = axis / (np.linalg.norm(axis) + 1e-12)
    s = math.sin(angle_rad * 0.5)
    return np.array([ax[0]*s, ax[1]*s, ax[2]*s, math.cos(angle_rad * 0.5)],
                    dtype=np.float64)


def _quat_mul(q: np.ndarray, r: np.ndarray) -> np.ndarray:
    """Hamilton product of two quaternions [x,y,z,w]."""
    x1, y1, z1, w1 = q
    x2, y2, z2, w2 = r
    return np.array([
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
    ], dtype=np.float64)


def _quat_to_matrix(q: np.ndarray) -> np.ndarray:
    """Convert unit quaternion to 4×4 rotation matrix (column-major for GL)."""
    x, y, z, w = q / (np.linalg.norm(q) + 1e-12)
    m = np.eye(4, dtype=np.float64)
    m[0, 0] = 1 - 2*(y*y + z*z)
    m[1, 0] = 2*(x*y + w*z)
    m[2, 0] = 2*(x*z - w*y)
    m[0, 1] = 2*(x*y - w*z)
    m[1, 1] = 1 - 2*(x*x + z*z)
    m[2, 1] = 2*(y*z + w*x)
    m[0, 2] = 2*(x*z + w*y)
    m[1, 2] = 2*(y*z - w*x)
    m[2, 2] = 1 - 2*(x*x + y*y)
    return m


def poses_match(a: dict, b: dict,
                pos_eps: float = 0.08, max_angle_deg: float = 0.5) -> bool:
    """True when two poses are the same viewpoint (below one key-frame of yaw)."""
    if np.linalg.norm(a["position"] - b["position"]) > pos_eps:
        return False
    qa, qb = a["orientation"], b["orientation"]
    dot = abs(float(np.dot(qa, qb))) / float(
        np.linalg.norm(qa) * np.linalg.norm(qb))
    return 2.0 * math.degrees(math.acos(min(dot, 1.0))) <= max_angle_deg


class Camera:
    """
    6-DOF camera that stores position (vec3) + orientation (quaternion).
    Call ``apply()`` to load the view matrix into the current GL matrix stack.
    """

    XY_MOVE_SPEED   = 0.15   # units per frame (W/A/S/D, planar motion)
    YAW_SPEED       = 0.015  # radians per frame (left/right arrows)
    PITCH_SPEED     = 0.025  # radians per frame (up/down arrows)
    HEIGHT_SPEED    = 0.15   # units per frame (page up/down)
    MAX_PITCH_DEG   = 85.0   # stops the camera flipping over the vertical

    def __init__(self,
                 position: np.ndarray = None,
                 yaw: float = 0.0,
                 pitch: float = 0.0):
        self.position: np.ndarray = (
            np.array(position, dtype=np.float64)
            if position is not None
            else np.array([0.0, 2.0, 5.0])
        )
        # Orientation stored as quaternion [x,y,z,w]
        self._orientation: np.ndarray = np.array([0.0, 0.0, 0.0, 1.0])

        if yaw or pitch:
            self._apply_yaw(yaw)
            self._apply_pitch(pitch)

    # axes derived from orientation

    @property
    def rotation_matrix(self) -> np.ndarray:
        return _quat_to_matrix(self._orientation)

    def _local_axis(self, col: int) -> np.ndarray:
        """Return a local axis vector (0=right, 1=up, 2=back)."""
        return self.rotation_matrix[:3, col]

    @property
    def right(self) -> np.ndarray:   return  self._local_axis(0)
    @property
    def up(self) -> np.ndarray:      return  self._local_axis(1)
    @property
    def forward(self) -> np.ndarray: return -self._local_axis(2)  # −Z = forward

    # rotation helpers

    def _apply_yaw(self, angle: float):
        """Rotate around world Y (yaw)."""
        q = _quat_from_axis_angle(np.array([0.0, 1.0, 0.0]), angle)
        self._orientation = _quat_mul(q, self._orientation)
        self._orientation /= np.linalg.norm(self._orientation)

    def _apply_pitch(self, angle: float):
        """Rotate around camera-local X (pitch), up to MAX_PITCH_DEG."""
        before = self._orientation.copy()
        old_steep, old_up = abs(self.forward[1]), self.up[1]
        q = _quat_from_axis_angle(self.right, angle)
        self._orientation = _quat_mul(q, self._orientation)
        self._orientation /= np.linalg.norm(self._orientation)

        # A pose already past the limit may still pitch back towards level.
        limit = math.sin(math.radians(self.MAX_PITCH_DEG))
        steep = abs(self.forward[1])
        if ((steep > limit and steep > old_steep)
                or (self.up[1] < 0 <= old_up)):
            self._orientation = before

    # movement

    def move_forward(self, amount: float = 1.0):
        # Constrain forward motion to the XZ plane (keep Y unchanged).
        planar_forward = self.forward.copy()
        planar_forward[1] = 0.0
        n = np.linalg.norm(planar_forward)
        if n < 1e-9:
            return
        planar_forward /= n
        self.position += planar_forward * self.XY_MOVE_SPEED * amount

    def move_backward(self, amount: float = 1.0):
        # Constrain backward motion to the XZ plane (keep Y unchanged).
        planar_forward = self.forward.copy()
        planar_forward[1] = 0.0
        n = np.linalg.norm(planar_forward)
        if n < 1e-9:
            return
        planar_forward /= n
        self.position -= planar_forward * self.XY_MOVE_SPEED * amount

    def strafe_left(self, amount: float = 1.0):
        self.position -= self.right * self.XY_MOVE_SPEED * amount

    def strafe_right(self, amount: float = 1.0):
        self.position += self.right * self.XY_MOVE_SPEED * amount

    def move_up(self, amount: float = 1.0):
        self.position[1] += self.HEIGHT_SPEED * amount

    def move_down(self, amount: float = 1.0):
        self.position[1] -= self.HEIGHT_SPEED * amount

    def yaw_left(self, amount: float = 1.0):
        self._apply_yaw( self.YAW_SPEED * amount)

    def yaw_right(self, amount: float = 1.0):
        self._apply_yaw(-self.YAW_SPEED * amount)

    def pitch_up(self, amount: float = 1.0):
        self._apply_pitch( self.PITCH_SPEED * amount)

    def pitch_down(self, amount: float = 1.0):
        self._apply_pitch(-self.PITCH_SPEED * amount)

    # pose snapshot / restore

    def get_pose(self) -> dict:
        return {
            "position":    self.position.copy(),
            "orientation": self._orientation.copy(),
        }

    def set_pose(self, pose: dict):
        self.position     = pose["position"].copy()
        self._orientation = pose["orientation"].copy()

    # OpenGL integration

    def apply(self):
        """
        Load the camera's view matrix into GL_MODELVIEW.
        Assumes GL_MODELVIEW is already active.
        """
        R = self.rotation_matrix          # 4×4
        # View matrix = R^T * T(-pos)
        # Build it manually for clarity
        glLoadIdentity()

        # Rotate (transpose = inverse for rotation)
        RT = R.T
        gl_matrix = RT.flatten(order='F')   # column-major
        # glMultMatrixd expects column-major
        m16 = list(RT[0, :3]) + [0.0] + list(RT[1, :3]) + [0.0] + \
              list(RT[2, :3]) + [0.0, 0.0, 0.0, 0.0, 1.0]
        # Easier: use gluLookAt
        eye    = self.position
        center = self.position + self.forward
        up_v   = self.up
        gluLookAt(eye[0],    eye[1],    eye[2],
                  center[0], center[1], center[2],
                  up_v[0],   up_v[1],   up_v[2])

    def get_view_matrix(self) -> np.ndarray:
        """Return the 4×4 view matrix as a numpy array (row-major)."""
        eye    = self.position
        f      = self.forward
        u      = self.up
        r      = self.right
        # Standard lookAt formula
        m = np.array([
            [ r[0],  r[1],  r[2], -np.dot(r, eye)],
            [ u[0],  u[1],  u[2], -np.dot(u, eye)],
            [-f[0], -f[1], -f[2],  np.dot(f, eye)],
            [ 0.0,   0.0,   0.0,   1.0           ],
        ], dtype=np.float64)
        return m

    def get_rotation_vector(self) -> np.ndarray:
        """Return OpenCV-compatible rvec (Rodrigues) from orientation quaternion."""
        import cv2  # pyright: ignore[reportMissingImports]
        R3 = self.rotation_matrix[:3, :3]
        # Camera→World rotation; OpenCV wants World→Camera
        R_cv = R3.T
        rvec, _ = cv2.Rodrigues(R_cv)
        return rvec

    def get_translation_vector(self) -> np.ndarray:
        """Return OpenCV-compatible tvec."""
        R3 = self.rotation_matrix[:3, :3]
        t = -R3.T @ self.position
        return t.reshape(3, 1)

    def set_from_rvec_tvec(self, rvec: np.ndarray, tvec: np.ndarray):
        """Load pose from OpenCV solvePnP output (rvec, tvec)."""
        import cv2  # pyright: ignore[reportMissingImports]
        R_cv, _ = cv2.Rodrigues(rvec)
        # OpenCV: World→Camera.  OpenGL: Camera→World = R_cv.T
        R_gl = R_cv.T
        self.position = (-R_gl @ tvec.flatten())

        # Correct for OpenCV (Y-down, Z-forward) vs OpenGL (Y-up, Z-backward)
        # by applying a 180-degree rotation around local X axis
        Rx_180 = np.array([
            [1.0,  0.0,  0.0],
            [0.0, -1.0,  0.0],
            [0.0,  0.0, -1.0]
        ], dtype=np.float64)
        R_gl = R_gl @ Rx_180

        # Build quaternion from R_gl
        m44 = np.eye(4, dtype=np.float64)
        m44[:3, :3] = R_gl
        # Shepperd's method
        tr = R_gl[0,0] + R_gl[1,1] + R_gl[2,2]
        if tr > 0:
            s  = 0.5 / math.sqrt(tr + 1.0)
            w  = 0.25 / s
            x  = (R_gl[2,1] - R_gl[1,2]) * s
            y  = (R_gl[0,2] - R_gl[2,0]) * s
            z  = (R_gl[1,0] - R_gl[0,1]) * s
        elif R_gl[0,0] > R_gl[1,1] and R_gl[0,0] > R_gl[2,2]:
            s  = 2.0 * math.sqrt(1.0 + R_gl[0,0] - R_gl[1,1] - R_gl[2,2])
            w  = (R_gl[2,1] - R_gl[1,2]) / s
            x  = 0.25 * s
            y  = (R_gl[0,1] + R_gl[1,0]) / s
            z  = (R_gl[0,2] + R_gl[2,0]) / s
        elif R_gl[1,1] > R_gl[2,2]:
            s  = 2.0 * math.sqrt(1.0 + R_gl[1,1] - R_gl[0,0] - R_gl[2,2])
            w  = (R_gl[0,2] - R_gl[2,0]) / s
            x  = (R_gl[0,1] + R_gl[1,0]) / s
            y  = 0.25 * s
            z  = (R_gl[1,2] + R_gl[2,1]) / s
        else:
            s  = 2.0 * math.sqrt(1.0 + R_gl[2,2] - R_gl[0,0] - R_gl[1,1])
            w  = (R_gl[1,0] - R_gl[0,1]) / s
            x  = (R_gl[0,2] + R_gl[2,0]) / s
            y  = (R_gl[1,2] + R_gl[2,1]) / s
            z  = 0.25 * s
        self._orientation = np.array([x, y, z, w], dtype=np.float64)
        self._orientation /= np.linalg.norm(self._orientation)
