"""
3D Interactive Graphics & Pose Estimation
==========================================
Main entry point. Initialises GLFW, creates the dual-viewport window,
and runs the main event/render loop.

Controls
--------
Arrow keys      : translate / rotate camera
< / >           : move camera vertically (down / up)
R               : toggle Record Mode
B               : (in Record Mode) bookmark current pose
Ctrl+R          : enter Playback Mode
Arrow keys      : (in Playback Mode) step through recorded poses
P               : toggle Picking Mode; left-click terrain in Camera View
C               : (≥4 picks) compute PnP pose estimate
T               : toggle Camera-View diff overlay (true vs computed)
ESC             : quit
"""

import sys
import glfw  # pyright: ignore[reportMissingImports]
from OpenGL.GL import *

from core.app import App


def main():
    if not glfw.init():
        sys.exit("GLFW initialisation failed")

    # Request OpenGL 2.1 compatibility profile (GL_SELECT is legacy)
    glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 2)
    glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 1)

    width, height = 1400, 700
    window = glfw.create_window(width, height,
                                "3D Terrain — Pose Estimation", None, None)
    if not window:
        glfw.terminate()
        sys.exit("Window creation failed")

    glfw.make_context_current(window)
    glfw.swap_interval(1)            # vsync

    app = App(window, width, height)

    # register callbacks
    glfw.set_framebuffer_size_callback(window, app.on_resize)
    glfw.set_key_callback(window, app.on_key)
    glfw.set_mouse_button_callback(window, app.on_mouse_button)

    # main loop
    while not glfw.window_should_close(window):
        app.update()
        app.render()
        glfw.swap_buffers(window)
        glfw.poll_events()

    glfw.terminate()


if __name__ == "__main__":
    # Accept optional heightmap path as CLI argument
    import os
    if len(sys.argv) > 1:
        os.environ["HEIGHTMAP_PATH"] = sys.argv[1]
    main()
