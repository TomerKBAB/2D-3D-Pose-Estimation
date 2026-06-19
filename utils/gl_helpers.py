"""
Convenience wrappers around OpenGL setup calls:
  • OpenGL lighting configuration.
  • Projection matrix helpers.
  • Axis / grid rendering for the Global View.
  • Text rendering via GLUT bitmap fonts.
  • Screen-space overlay utilities.
"""

from OpenGL.GL import *
from OpenGL.GLU import *
from OpenGL.GLUT import *
import numpy as np


# lighting

def setup_lighting():
    glEnable(GL_LIGHTING)
    glEnable(GL_LIGHT0)
    glEnable(GL_DEPTH_TEST)
    glEnable(GL_COLOR_MATERIAL)
    glColorMaterial(GL_FRONT_AND_BACK, GL_AMBIENT_AND_DIFFUSE)
    glShadeModel(GL_SMOOTH)

    glLightfv(GL_LIGHT0, GL_POSITION, [100.0, 200.0,  80.0, 1.0])
    glLightfv(GL_LIGHT0, GL_DIFFUSE,  [ 0.9,   0.88,  0.82, 1.0])
    glLightfv(GL_LIGHT0, GL_AMBIENT,  [ 0.35,  0.35,  0.40, 1.0])
    glLightfv(GL_LIGHT0, GL_SPECULAR, [ 0.3,   0.3,   0.3,  1.0])

    glMaterialf(GL_FRONT, GL_SHININESS, 20.0)


def setup_lighting_alt():
    """Alternate lighting for Feature Mode RUN (lighting experiment)."""
    glEnable(GL_LIGHTING)
    glEnable(GL_LIGHT0)
    glEnable(GL_DEPTH_TEST)
    glEnable(GL_COLOR_MATERIAL)
    glColorMaterial(GL_FRONT_AND_BACK, GL_AMBIENT_AND_DIFFUSE)
    glShadeModel(GL_SMOOTH)

    glLightfv(GL_LIGHT0, GL_POSITION, [-60.0, 120.0, -140.0, 1.0])
    glLightfv(GL_LIGHT0, GL_DIFFUSE,  [ 0.55,  0.60,  0.75, 1.0])
    glLightfv(GL_LIGHT0, GL_AMBIENT,  [ 0.55,  0.50,  0.45, 1.0])
    glLightfv(GL_LIGHT0, GL_SPECULAR, [ 0.15,  0.15,  0.20, 1.0])

    glMaterialf(GL_FRONT, GL_SHININESS, 12.0)


def disable_lighting():
    glDisable(GL_LIGHTING)


# projection

def set_perspective(fov_deg: float, width: int, height: int,
                    near: float = 0.05, far: float = 2000.0):
    glMatrixMode(GL_PROJECTION)
    glLoadIdentity()
    aspect = width / max(height, 1)
    gluPerspective(fov_deg, aspect, near, far)
    glMatrixMode(GL_MODELVIEW)


def set_ortho_2d(width: int, height: int):
    """Set orthographic projection matching pixel coordinates."""
    glMatrixMode(GL_PROJECTION)
    glLoadIdentity()
    gluOrtho2D(0, width, 0, height)
    glMatrixMode(GL_MODELVIEW)
    glLoadIdentity()


# scene decorations

def draw_world_axes(length: float = 5.0):
    """Draw XYZ axes in red/green/blue from the origin."""
    glDisable(GL_LIGHTING)
    glLineWidth(2.5)
    glBegin(GL_LINES)
    glColor3f(1, 0, 0); glVertex3f(0,0,0); glVertex3f(length, 0, 0)
    glColor3f(0, 1, 0); glVertex3f(0,0,0); glVertex3f(0, length, 0)
    glColor3f(0, 0, 1); glVertex3f(0,0,0); glVertex3f(0, 0, length)
    glEnd()
    glLineWidth(1.0)


def draw_ground_grid(size: float = 20.0, step: float = 1.0, y: float = -0.05):
    """Draw a faint grey reference grid on the XZ plane."""
    glDisable(GL_LIGHTING)
    glColor4f(0.4, 0.4, 0.4, 0.4)
    glLineWidth(0.5)
    glBegin(GL_LINES)
    x = -size
    while x <= size:
        glVertex3f(x, y, -size)
        glVertex3f(x, y,  size)
        x += step
    z = -size
    while z <= size:
        glVertex3f(-size, y, z)
        glVertex3f( size, y, z)
        z += step
    glEnd()
    glLineWidth(1.0)


# text rendering

_glut_initialised = False

def _ensure_glut():
    global _glut_initialised
    if not _glut_initialised:
        try:
            glutInit()
        except Exception:
            pass
        _glut_initialised = True


def draw_text_2d(x: int, y: int, text: str,
                 color=(1.0, 1.0, 1.0),
                 font=None):
    """
    Render ``text`` at screen position (x, y) using GLUT bitmap fonts.
    Requires an active orthographic projection covering pixel coordinates.
    """
    if font is None:
        font = GLUT_BITMAP_HELVETICA_12 # type: ignore
    _ensure_glut()
    glDisable(GL_LIGHTING)
    glColor3f(*color)
    glRasterPos2i(x, y)
    for ch in text:
        try:
            glutBitmapCharacter(font, ord(ch))
        except Exception:
            pass


def draw_viewport_border(x: int, y: int, w: int, h: int,
                         color=(0.6, 0.6, 0.6)):
    """Draw a rectangle outline around a viewport in screen space."""
    glDisable(GL_LIGHTING)
    glColor3f(*color)
    glLineWidth(1.5)
    glBegin(GL_LINE_LOOP)
    glVertex2i(x,     y)
    glVertex2i(x + w, y)
    glVertex2i(x + w, y + h)
    glVertex2i(x,     y + h)
    glEnd()
    glLineWidth(1.0)


# sky / background

def draw_sky_gradient(width: int, height: int):
    """
    Draw a full-screen sky gradient (horizon to zenith) as a 2D overlay.
    Call before rendering the 3D scene.
    """
    glMatrixMode(GL_PROJECTION)
    glPushMatrix()
    glLoadIdentity()
    gluOrtho2D(0, 1, 0, 1)
    glMatrixMode(GL_MODELVIEW)
    glPushMatrix()
    glLoadIdentity()

    glDisable(GL_DEPTH_TEST)
    glDisable(GL_LIGHTING)

    glBegin(GL_QUADS)
    # Bottom (horizon) – warm light blue
    glColor3f(0.62, 0.78, 0.92)
    glVertex2f(0, 0)
    glVertex2f(1, 0)
    # Top (zenith) – deep blue
    glColor3f(0.18, 0.35, 0.68)
    glVertex2f(1, 1)
    glVertex2f(0, 1)
    glEnd()

    glEnable(GL_DEPTH_TEST)

    glPopMatrix()
    glMatrixMode(GL_PROJECTION)
    glPopMatrix()
    glMatrixMode(GL_MODELVIEW)


# HUD helpers

def draw_hud_background(x: int, y: int, w: int, h: int,
                         alpha: float = 0.45):
    """Semi-transparent dark rectangle for text backgrounds."""
    glEnable(GL_BLEND)
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
    glColor4f(0.0, 0.0, 0.0, alpha)
    glBegin(GL_QUADS)
    glVertex2i(x,     y)
    glVertex2i(x + w, y)
    glVertex2i(x + w, y + h)
    glVertex2i(x,     y + h)
    glEnd()
    glDisable(GL_BLEND)


def draw_hud_chip(x: int, y: int, w: int, h: int, alpha: float = 0.2):
    """Semi-transparent chip behind a HUD key-group label."""
    draw_hud_background(x, y, w, h, alpha)


def text_width(text: str, font=None) -> int:
    """Return pixel width of ``text`` for a GLUT bitmap font."""
    if font is None:
        font = GLUT_BITMAP_HELVETICA_12  # type: ignore
    _ensure_glut()
    width = 0
    for ch in text:
        try:
            width += glutBitmapWidth(font, ord(ch))
        except Exception:
            pass
    return width
