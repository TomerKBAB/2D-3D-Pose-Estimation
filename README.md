# 3D Interactive Graphics & Pose Estimation

A modular Python/OpenGL application featuring a dual-viewport split-screen
terrain renderer with 6-DOF camera navigation, camera-path recording,
3D point picking, and OpenCV `solvePnP` pose estimation.

```
┌─────────────────────┬─────────────────────┐
│                     │                     │
│    GLOBAL VIEW      │    CAMERA VIEW      │
│  (fixed orbit cam)  │  (your 6-DOF cam)   │
│                     │                     │
└─────────────────────┴─────────────────────┘
```

---

## Project Structure

```
terrain3d/
├── main.py                   Entry point & GLFW bootstrap
│
├── core/
│   ├── app.py                App controller — wires all subsystems
│   ├── camera.py             6-DOF Camera (quaternion orientation)
│   ├── terrain.py            Heightmap → triangulated mesh (VBO/IBO)
│   └── recorder.py           Pose recording & playback
│
├── picking/
│   └── picker.py             Color-picking, trackers, solvePnP
│
├── ui/
│   └── renderer.py           Dual-viewport renderer + HUD
│
└── utils/
    ├── gl_helpers.py         Lighting, text, grid, sky helpers
    └── generate_heightmap.py Standalone RAW heightmap generator
```

---

## Installation

```bash
pip install glfw PyOpenGL PyOpenGL_accelerate opencv-python numpy
```

On Linux you may also need system packages for OpenGL and GLUT:

```bash
sudo apt install libgl1 freeglut3-dev   # Debian/Ubuntu
sudo dnf install mesa-libGL freeglut-devel  # Fedora
```

---

## Running

```bash
# With the built-in procedural terrain (no file needed)
python main.py

# With a custom 8-bit RAW heightmap (square, e.g. 256×256 bytes)
python main.py path/to/terrain.raw

# Or PNG/BMP heightmap
python main.py path/to/heightmap.png
```

### Generating a heightmap

```bash
python utils/generate_heightmap.py heightmap.raw 256
```

This writes a 256×256 RAW file and a PNG preview.

---

## Controls

| Key | Action |
|-----|--------|
| **↑ / ↓** | Throttle ascend / descend |
| **← / →** | Rotate camera left / right (yaw) |
| **Page Up / Page Down** | Throttle up / down |
| **Up / Down** | Gimbal pitch up / down |
| **`<` / `>`** (comma/period) | Throttle descend / ascend (alternate) |
| **A / D** (or **Q / E**) | Roll/strafe left / right |
| **W / S** | Move forward / backward in XZ plane (Y locked) |
| **R** | Toggle Record Mode |
| **B** | (In Record Mode) Bookmark current pose |
| **Ctrl+R** | Enter / exit Playback Mode |
| **↑ / ↓** (in Playback) | Step forward / backward through poses |
| **P** | Toggle Pick Mode — left-click terrain in Camera View |
| **X** | Clear all picks |
| **C** | Compute estimated pose (requires ≥4 picks) |
| **T** | Toggle Camera-View diff overlay |
| **O** | Toggle center crosshair (`+`) in Camera View |
| **ESC** | Quit |

---

## Part A — Navigation & Recording

1. Fly with **W/S** forward/backward, **A/D** left/right roll-strafe, **←/→** yaw, **Page Up/Page Down** throttle, and **↑/↓** gimbal pitch (`<`/`>` are alternate throttle keys).
2. Press **R** to start recording.
3. Fly to interesting viewpoints and press **B** to bookmark each pose.
4. Press **R** again to stop recording.
5. Press **Ctrl+R** to enter Playback Mode.
6. Use **↑ / ↓** to step through the saved poses.

The Global View draws a green line and yellow markers along the recorded path.

---

## Part B — Picking & Pose Estimation

### Setup

Before picking, navigate to a viewpoint that clearly shows the terrain.
Press **P** to enter Pick Mode (the current camera pose is saved as
the **True Camera** for later comparison).

### Picking (Key `P` + left-click)

Click on the terrain in the **right (Camera) viewport**. The application:

1. Renders the terrain into an off-screen FBO where each triangle face
   is painted with a unique RGB color encoding its index (color-picking).
2. Reads the pixel under the cursor and decodes the face index.
3. Computes the face centroid as the 3D world point.
4. Records the 2D screen position + 3D world point as a correspondence.
5. Draws a **red pillar** at the 3D point in both viewports.

Repeat until you have ≥4 picks (more = better estimation).

### Compute Pose (Key `C`)

Calls `cv2.solvePnPRansac` (falls back to `cv2.solvePnP`) with:

- **Object points**: the 3D world coordinates of each picked face centroid.
- **Image points**: the 2D viewport coordinates of each click.
- **Camera matrix K**: built from viewport dimensions and FOV angle.

The estimated pose is displayed:
- **Global View**: an orange frustum glyph shows the computed camera
  next to the green true-camera glyph.
- **Camera View** (press **T**): a semi-transparent pixel-difference
  overlay shows where the two views disagree (amplified 3×).

---

## Architecture Notes

### Camera (`core/camera.py`)

Orientation is stored as a unit quaternion `[x, y, z, w]` to avoid
gimbal lock. All rotations are composed via Hamilton product.
`gluLookAt` is used to load the view matrix into the GL stack.

The camera exposes:
- `get_pose()` / `set_pose()` — for recording / playback.
- `get_rotation_vector()` / `get_translation_vector()` — for OpenCV.
- `set_from_rvec_tvec()` — reconstructs pose from `solvePnP` output.

### Terrain (`core/terrain.py`)

The heightmap is converted to a triangulated grid using efficient NumPy
broadcasting. VBOs are used for vertices, normals, and colors; an IBO
stores triangle indices. Per-vertex normals are computed by accumulating
face cross-products with `np.add.at`.

For color-picking, each face is drawn individually with a unique
`glColor3f(r, g, b)` encoding its index into 24 bits.

### Picking (`picking/picker.py`)

Uses a **color-picking framebuffer object (FBO)**:

1. A texture-backed FBO is created at Camera View resolution.
2. The terrain is rendered into it with per-face unique colors.
3. `glReadPixels` reads the pixel under the cursor.
4. The RGB triple is decoded back to a face index.

This avoids the deprecated `GL_SELECT` pipeline and works on all
modern OpenGL implementations.

### Renderer (`ui/renderer.py`)

`render_global()` and `render_camera_view()` each call `glViewport` +
`glScissor` to restrict rendering to their half of the window. The HUD
is rendered last in a full-window orthographic pass.

The diff overlay grabs pixel buffers from both true and computed camera
renders, computes `|true - computed|`, amplifies by 3×, uploads as a
texture, and blends it over the Camera View.

---

## Dependencies

| Package | Purpose |
|---------|---------|
| `glfw` | Window creation & event loop |
| `PyOpenGL` | OpenGL bindings (including GLUT for bitmap text) |
| `opencv-python` | `solvePnP`, image I/O |
| `numpy` | Mesh construction, matrix math, pixel buffers |
