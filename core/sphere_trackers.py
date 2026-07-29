"""
Pre-placed 3D tracker spheres for automatic color-buffer correspondences.

Each sphere has a unique integer ID encoded as RGB for FBO picking
(see trackers-mode.mdc).  Positions are snapped to terrain mesh vertices
at startup and remain fixed for the session.
"""

import math
import colorsys

import numpy as np
from OpenGL.GL import *
from OpenGL.GLU import *

from utils.user_messages import notify


def encode_id(i: int) -> tuple[float, float, float]:
    """Encode integer ID to normalized RGB for OpenGL color picking."""
    r = (i & 0x000000FF) / 255.0
    g = ((i & 0x0000FF00) >> 8) / 255.0
    b = ((i & 0x00FF0000) >> 16) / 255.0
    return (r, g, b)


def decode_id(r: int, g: int, b: int) -> int:
    """Decode RGB bytes back to integer ID."""
    return int(r) + int(g) * 256 + int(b) * 256 * 256


def _display_color(index: int, total: int) -> tuple[float, float, float]:
    """HSV hue spread for human-readable sphere colors."""
    hue = index / max(total, 1)
    r, g, b = colorsys.hsv_to_rgb(hue, 0.85, 0.95)
    return (r, g, b)


class SphereTrackers:
    """Fixed set of colored 3D spheres used as automatic PnP landmarks."""

    def __init__(self, positions: list[np.ndarray], radius: float = 0.35):
        self.positions = positions
        self.radius = radius
        self._quadric = gluNewQuadric()

    @classmethod
    def from_terrain(cls, terrain, count: int = 10, radius: float = 0.35) -> "SphereTrackers":
        """Place spheres on an evenly spaced grid of terrain mesh vertices."""
        margin = max(2, min(terrain.depth, terrain.width) // 16)
        n_side = int(math.ceil(math.sqrt(count)))

        rows = np.linspace(margin, terrain.depth - 1 - margin, n_side, dtype=int)
        cols = np.linspace(margin, terrain.width - 1 - margin, n_side, dtype=int)

        positions: list[np.ndarray] = []
        for row in rows:
            for col in cols:
                if len(positions) >= count:
                    break
                vtx = terrain.get_vertex_at_grid(int(row), int(col))
                center = vtx.copy()
                center[1] += radius
                positions.append(center.astype(np.float64))
            if len(positions) >= count:
                break

        notify(f"[SphereTrackers] Placed {len(positions)} spheres on terrain.")
        return cls(positions, radius)

    def __len__(self) -> int:
        return len(self.positions)

    def draw(self):
        """Draw lit spheres with distinct display colors."""
        glEnable(GL_LIGHTING)
        glEnable(GL_COLOR_MATERIAL)
        glColorMaterial(GL_FRONT_AND_BACK, GL_AMBIENT_AND_DIFFUSE)

        for i, pos in enumerate(self.positions):
            r, g, b = _display_color(i, len(self.positions))
            glPushMatrix()
            glTranslatef(float(pos[0]), float(pos[1]), float(pos[2]))
            glColor3f(r, g, b)
            gluSphere(self._quadric, self.radius, 16, 16)
            glPopMatrix()

    def draw_for_picking(self):
        """Draw flat ID-colored spheres for color-buffer auto-picking."""
        glDisable(GL_LIGHTING)
        glDisable(GL_TEXTURE_2D)

        for i, pos in enumerate(self.positions):
            r, g, b = encode_id(i)
            glPushMatrix()
            glTranslatef(float(pos[0]), float(pos[1]), float(pos[2]))
            glColor3f(r, g, b)
            gluSphere(self._quadric, self.radius, 16, 16)
            glPopMatrix()
