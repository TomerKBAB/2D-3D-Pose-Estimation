"""
3D Interactive Graphics & Pose Estimation
==========================================
Main entry point. Initialises GLFW (OpenGL 2.1 compatibility context),
creates the dual-viewport window, and runs the main event/render loop.

Optional CLI: ``python main.py <heightmap>`` sets HEIGHTMAP_PATH for Terrain.

Controls (summary; see README.md for full mode tables)
------------------------------------------------------
Navigate: W/S forward-back, A/D strafe, arrows yaw/pitch,
          Page Up/Down vertical, scroll zoom Global View,
          Home reset Global View,
          R record, I trackers mode, F feature mode,
          V ref view (feature PRE), Ctrl+R playback
Trackers: I off, B capture, N/M step captures, T diff overlay
Playback: Left/Right or Page Up/Down step poses; R back to record
Pick:     P toggle; click Camera View (2D) then Global View (3D);
          C compute pose (≥4 pairs); X clear, T diff overlay, O crosshair
ESC       : quit
"""

import sys
import glfw  # pyright: ignore[reportMissingImports]
from OpenGL.GL import *
from OpenGL.GLUT import glutBitmapCharacter
from OpenGL.error import NullFunctionError

from core.app import App


def main():
    if not glfw.init():
        sys.exit("GLFW initialisation failed")

    # OpenGL 2.1 compatibility: fixed-function pipeline + GLUT bitmap text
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

    missing = ("Missing OpenGL libraries (GLU / GLUT). On Debian/Ubuntu: "
               "sudo apt install libglu1-mesa freeglut3-dev")
    if not bool(glutBitmapCharacter):
        glfw.terminate()
        sys.exit(missing)
    try:
        app = App(window, width, height)
    except NullFunctionError as exc:
        glfw.terminate()
        sys.exit(f"{missing}\n{exc}")
    except (FileNotFoundError, ValueError) as exc:
        glfw.terminate()
        sys.exit(str(exc))
    fb_w, fb_h = glfw.get_framebuffer_size(window)
    app.on_resize(window, fb_w, fb_h)

    # register callbacks
    glfw.set_framebuffer_size_callback(window, app.on_resize)

    def on_window_resize(win, w, h):
        fb_w, fb_h = glfw.get_framebuffer_size(win)
        if fb_w > 0 and fb_h > 0:
            app.on_resize(win, fb_w, fb_h)

    glfw.set_window_size_callback(window, on_window_resize)
    glfw.set_key_callback(window, app.on_key)
    glfw.set_mouse_button_callback(window, app.on_mouse_button)
    glfw.set_scroll_callback(window, app.on_scroll)
    glfw.set_window_focus_callback(window, app.on_window_focus)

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
