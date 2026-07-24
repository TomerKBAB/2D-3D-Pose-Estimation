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

**Windows (first time)** — create and activate the project virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**Run** (after setup):

```powershell
.\.venv\Scripts\Activate.ps1
python main.py
```

If `Activate.ps1` is blocked, allow scripts for your user account once:

```powershell
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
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

**Windows** — use the project `.venv` so `python` and `pip` resolve correctly.
Python packages from `pip` are usually enough. Use a GPU driver that supports
OpenGL 2.1. Bitmap HUD text uses GLUT via PyOpenGL. In Cursor/VS Code, opening
a terminal auto-activates `.venv` when `.vscode/settings.json` is present.

**Linux** — you may also need system OpenGL / GLUT libraries:

```bash
sudo apt install libgl1 freeglut3-dev   # Debian/Ubuntu
sudo dnf install mesa-libGL freeglut-devel  # Fedora
```

---



## Application modes

The app is always in one **interaction mode**. Recording is a separate
**recorder state** that can be active while you navigate.


| Mode / state  | Enter                             | Exit                                                                   | What you can do                                                                         | Movement keys              |
| ------------- | --------------------------------- | ---------------------------------------------------------------------- | --------------------------------------------------------------------------------------- | -------------------------- |
| **NAVIGATE**  | Default; exit PICK with **P**     | —                                                                      | Fly, record (**R** / **B**), enter pick (**P**), enter trackers (**I**)                 | Enabled                    |
| **TRACKERS**  | **I** (from Navigation)           | **I**                                                                  | **B** capture, **N** / **M** step, **T** diff                                           | Enabled                    |
| **RECORDING** | **R** (from Navigation)           | **R** again                                                            | **B** bookmarks current pose; **Ctrl+R** enters playback (needs bookmarks)              | Enabled (same as navigate) |
| **PLAYBACK**  | **Ctrl+R** (while recording)      | **R** → Record, then **R** → Navigation                              | **←/→** or **Page Up/Page Down** step poses; **P** for playback picking               | Disabled                   |
| **PICK**      | **P** (from Navigation)           | **P** (clears picks)                                                   | Manual pick: **Camera View** (2D) then **Global View** (3D); **C**, **X**, **T**, **O** | Disabled                   |


In **PLAYBACK** and **PICK**, continuous flight keys (WASD, pitch, yaw, vertical)
do not run.

---



## Controls

Keys work as listed unless your mode disables movement (see table above).

### Navigation (NAVIGATE and while RECORDING)


| Key                        | Action                                                                 |
| -------------------------- | ---------------------------------------------------------------------- |
| **W / S**                  | Move forward / backward (XZ plane; height unchanged)                   |
| **A / D** or **Q / E**     | Strafe left / right                                                    |
| **← / →**                  | Yaw left / right                                                       |
| **↑ / ↓**                  | Pitch up / down                                                        |
| **Page Up / Page Down**    | Move up / down                                                         |
| `**,` / `.`** (`<` / `>`)  | Move down / up (alternate)                                             |
| **Scroll** (Global View)   | Zoom toward cursor (orbit or drone-angle mode; hover left 3D view)     |
| **Home**                   | Reset Global View to auto-fit orbit (clears drone-angle mode and zoom) |
| **Drone btn** (Global HUD) | Snap Global View to drone angle; returns to orbit when drone moves     |
| **R**                      | Toggle recording on / off (Navigation ↔ Record)                        |
| **B**                      | Bookmark pose while recording; feature capture (Feature RUN)           |
| **I**                      | Toggle Trackers mode (from Navigation only)                            |
| **F**                      | Enter Feature PRE from Navigation; exit PRE/RUN back to Navigation       |
| **Enter**                  | Advance Feature PRE → RUN (requires ≥4 landmarks)                      |
| **V**                      | Register reference view (Feature PRE only)                             |
| **N / M**                  | Step feature timesteps (Feature PRE/RUN)                               |
| **Ctrl+R**                 | Enter playback while recording (needs bookmarked poses)                  |
| **P**                      | Toggle pick mode (from Navigation or playback)                         |
| **ESC**                    | Quit                                                                   |




### Trackers (TRACKERS mode)


| Key                     | Action                                     |
| ----------------------- | ------------------------------------------ |
| **W / S**               | Move forward / backward                    |
| **A / D** or **Q / E**  | Strafe left / right                        |
| **← / →**               | Yaw left / right                           |
| **↑ / ↓**               | Pitch up / down                            |
| **Page Up / Page Down** | Move up / down                             |
| `**,` / `.`**           | Move down / up (alternate)                 |
| **B**                   | Auto-pick spheres + PnP capture            |
| **N / M**               | Step tracker captures forward / back       |
| **T**                   | Toggle true vs estimated view diff overlay |
| **I**                   | Exit Trackers mode → NAVIGATE              |
| **ESC**                 | Quit                                       |




### Playback (PLAYBACK mode)


| Key                     | Action                               |
| ----------------------- | ------------------------------------ |
| **← / →**               | Previous / next bookmarked pose      |
| **Page Up / Page Down** | Next / previous pose (same as ← / →) |
| **P**                   | Toggle playback picking              |
| **R**                   | Return to Record                     |




### Picking & pose (PICK mode, plus global keys)


| Key                        | Action                                                   |
| -------------------------- | -------------------------------------------------------- |
| **P**                      | Exit pick mode → NAVIGATE (clears all picks)             |
| **Left-click Camera View** | Set 2D image point (yellow marker)                       |
| **Left-click Global View** | Set matching 3D terrain point (completes pair)           |
| **Drone btn** (Global HUD) | Snap drone-angle view; returns to orbit when drone moves |
| **C**                      | Compute pose from picks (needs ≥4)                       |
| **X**                      | Clear all picks                                          |
| **T**                      | Toggle true vs estimated view diff overlay               |
| **O**                      | Toggle center crosshair in Camera View                   |
| **ESC**                    | Quit                                                     |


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
3. For each correspondence: left-click a feature in **Camera View** (2D), then left-click the matching point on terrain in **Global View** (3D). Repeat ≥4 times.
4. Press **C** to run pose estimation.
5. In the Global View, compare green (true) and orange (estimated) camera glyphs.
6. Press **T** in pick mode (or after computing) for a pixel diff overlay in Camera View.



### Part C — Trackers mode (automatic correspondences)

Colored 3D spheres are placed on the terrain at startup. Press **I** from
Navigate mode (recorder idle, Feature Mode off) to enter Trackers mode. **B**
automatically picks visible spheres via the color buffer, runs PnP, and stores
both true and computed camera poses.

1. Fly to a viewpoint where several colored spheres are visible (≥4).
2. Press **I** to enter Trackers mode.
3. Press **B** — true pose saved, spheres auto-picked, pose computed.
4. Repeat from new viewpoints to build a fly-through.
5. Press **N** / **M** to step through tracker captures; **T** for diff overlay.
6. Press **I** to exit; Global View shows green (true) and orange (computed) paths.

While **recording** (`R` on), **B** bookmarks navigation poses only (Part A).
Entering recording, playback, pick, or Feature mode exits Trackers automatically.

See [docs/trackers_mode.md](docs/trackers_mode.md) for details.

### Part D — 2D Feature Matching Mode

Build a landmark map from SIFT feature keypoints in reference views, then estimate pose by
descriptor matching at runtime. Press **F** to enter Feature PRE from Navigation.

1. Press **F** → PRE; fly to a viewpoint → **V** (detect feature keypoints).
2. Press **P** → click keypoint in **Camera View**, then 3D point in **Global View**; repeat for ≥4 landmarks across views.
3. Press **Enter** → RUN (alternate lighting enabled). Press **F** to exit PRE or RUN.
4. Fly to new viewpoints → **B** captures true + computed poses via matching.
5. **N** / **M** step captures; **T** diff; Global View shows true vs computed paths.

See [docs/feature_matching_mode.md](docs/feature_matching_mode.md) for details.

### Playback picks (bonus)

Per-pose picking during navigation playback (not part of the PDF spec):

1. Start recording (**R**), bookmark poses (**B**), enter playback with **Ctrl+R** while recording.
2. Press **P** at a bookmarked pose to pick 2D–3D correspondences for that viewpoint.
3. Press **C** to compute pose; picks and results are stored for the current pose.
4. Step to another pose with **←/→** — picks for the previous pose are saved and hidden; the new pose shows its own picks (empty if none yet).
5. Step back to restore that pose's picks; add more or recompute as needed.
6. Press **P** again to exit pick mode without clearing per-pose picks. **X** clears picks for the current pose only.

See [docs/playback_picks.md](docs/playback_picks.md) for details.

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
│   ├── recorder.py         Pose bookmarks & playback
│   ├── feature_map.py      SIFT landmark database (Part D)
│   └── sphere_trackers.py  ID-colored 3D tracker spheres
├── picking/
│   ├── picker.py           Color-picking FBO + solvePnP
│   └── feature_matcher.py  SIFT/ORB detect/match helpers
├── ui/
│   └── renderer.py         Dual viewports + HUD
└── utils/
    ├── gl_helpers.py       Lighting, grid, text, sky
    └── generate_heightmap.py
```

---



## Dependencies


| Package         | Purpose                            |
| --------------- | ---------------------------------- |
| `glfw`          | Window and input                   |
| `PyOpenGL`      | OpenGL bindings (GLUT bitmap text) |
| `opencv-python` | `solvePnP`, heightmap I/O          |
| `numpy`         | Mesh math, buffers                 |


See [requirements.txt](requirements.txt) for pinned minimum versions.