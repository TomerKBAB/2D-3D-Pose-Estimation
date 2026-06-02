# 2D–3D Pose Estimation on Terrain

Educational Python/OpenGL desktop app: explore a 3D heightmap terrain in a
split-screen viewer, record camera paths, pick 2D–3D correspondences on the mesh,
and estimate camera pose with OpenCV `solvePnP` / `solvePnPRansac`.

```
┌─────────────────────┬─────────────────────┐
│                     │                     │
│    GLOBAL VIEW      │    CAMERA VIEW      │
│  (fixed orbit cam)  │  (your 6-DOF cam)   │
│                     │                     │
└─────────────────────┴─────────────────────┘
```

Implementation details: [docs/](docs/).

---

## Quick start

```bash
pip install -r requirements.txt
python main.py
```

With a bundled heightmap:

```bash
python main.py maps/north_israel.png
```

Generate a synthetic RAW heightmap:

```bash
python utils/generate_heightmap.py heightmap.raw 256
```

---

## Installation

```bash
pip install -r requirements.txt
```

### Platform notes

**Windows** — Python packages from `pip` are usually enough. Use a GPU driver
that supports OpenGL 2.1. Bitmap HUD text uses GLUT via PyOpenGL.

**Linux** — you may also need system OpenGL / GLUT libraries:

```bash
sudo apt install libgl1 freeglut3-dev   # Debian/Ubuntu
sudo dnf install mesa-libGL freeglut-devel  # Fedora
```

---

## Application modes

The app is always in one **interaction mode**. Recording is a separate
**recorder state** that can be active while you navigate.

| Mode / state | Enter | Exit | What you can do | Movement keys |
|--------------|-------|------|-----------------|---------------|
| **NAVIGATE** | Default; exit PICK with **P** | — | Fly, record (**R** / **B**), enter pick (**P**) | Enabled |
| **RECORDING** | **R** (from navigate) | **R** again | **B** bookmarks current pose | Enabled (same as navigate) |
| **PLAYBACK** | **Ctrl+R** (needs saved poses) | **Ctrl+R** | **←/→** or **Page Up/Page Down** step poses | Disabled |
| **PICK** | **P** | **P** | Left-click terrain in **Camera View**; **C**, **X**, **T**, **O** | Disabled |

In **PLAYBACK** and **PICK**, continuous flight keys (WASD, pitch, yaw, vertical)
do not run.

---

## Controls

Keys work as listed unless your mode disables movement (see table above).

### Navigation (NAVIGATE and while RECORDING)

| Key | Action |
|-----|--------|
| **W / S** | Move forward / backward (XZ plane; height unchanged) |
| **A / D** or **Q / E** | Strafe left / right |
| **← / →** | Yaw left / right |
| **↑ / ↓** | Pitch up / down |
| **Page Up / Page Down** | Move up / down |
| **`,` / `.`** (`<` / `>`) | Move down / up (alternate) |
| **R** | Toggle recording on / off |
| **B** | Bookmark pose (only while recording) |
| **Ctrl+R** | Enter playback (if poses exist) |
| **P** | Toggle pick mode |
| **ESC** | Quit |

### Playback (PLAYBACK mode)

| Key | Action |
|-----|--------|
| **← / →** | Previous / next bookmarked pose |
| **Page Up / Page Down** | Next / previous pose (same as ← / →) |
| **Ctrl+R** | Exit playback → NAVIGATE |

### Picking & pose (PICK mode, plus global keys)

| Key | Action |
|-----|--------|
| **P** | Exit pick mode → NAVIGATE |
| **Left-click** | Add pick on terrain in **Camera View** (right half) |
| **C** | Compute pose from picks (needs ≥4) |
| **X** | Clear all picks |
| **T** | Toggle true vs estimated view diff overlay |
| **O** | Toggle center crosshair in Camera View |
| **ESC** | Quit |

---

## Workflows

### Part A — Record and play back a path

1. Fly with the navigation keys above.
2. Press **R** to start recording.
3. Move to viewpoints and press **B** to bookmark each pose.
4. Press **R** to stop recording.
5. Press **Ctrl+R** to enter playback.
6. Use **←/→** or **Page Up/Page Down** to step through poses; **Ctrl+R** to exit.

The Global View shows a green path line and yellow markers for bookmarks.

### Part B — Pick points and estimate pose

1. Fly to a clear view of the terrain.
2. Press **P** — current camera is stored as the **true camera** for comparison.
3. Left-click the terrain in the **Camera View** (≥4 picks recommended).
4. Press **C** to run pose estimation.
5. In the Global View, compare green (true) and orange (estimated) camera glyphs.
6. Press **T** in pick mode (or after computing) for a pixel diff overlay in Camera View.

---

## Project layout

```
2D-3D-Pose-Estimation/
├── main.py                 Entry point (GLFW + main loop)
├── requirements.txt
├── maps/                   Sample PNG heightmaps
├── core/
│   ├── app.py              Modes, input routing, render loop
│   ├── camera.py           6-DOF camera (quaternion)
│   ├── terrain.py          Heightmap → mesh (VBO/IBO)
│   └── recorder.py         Pose bookmarks & playback
├── picking/
│   └── picker.py           Color-picking FBO + solvePnP
├── ui/
│   └── renderer.py         Dual viewports + HUD
└── utils/
    ├── gl_helpers.py       Lighting, grid, text, sky
    └── generate_heightmap.py
```

---

## Dependencies

| Package | Purpose |
|---------|---------|
| `glfw` | Window and input |
| `PyOpenGL` | OpenGL bindings (GLUT bitmap text) |
| `opencv-python` | `solvePnP`, heightmap I/O |
| `numpy` | Mesh math, buffers |

See [requirements.txt](requirements.txt) for pinned minimum versions.
