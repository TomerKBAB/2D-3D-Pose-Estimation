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

Implementation details: [Implementation documentation](#implementation-documentation) below.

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

**Ubuntu (first time)** — install the system packages, then create the project
virtual environment (run from the repository root):

```bash
sudo apt update
```

```bash
sudo apt install python3-venv libgl1 libglu1-mesa libglut-dev
```

```bash
python3 -m venv .venv
```

```bash
source .venv/bin/activate
```

```bash
pip install -r requirements.txt
```

**Run** (after setup):

```bash
source .venv/bin/activate
```

```bash
python main.py
```

Ubuntu has no `python` command outside the virtual environment, so activate
`.venv` in each new terminal before using the commands below. If something fails,
see [Ubuntu troubleshooting](#ubuntu-troubleshooting).

---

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

**Ubuntu / Debian** — follow the Ubuntu steps in [Quick start](#quick-start).

**Fedora** — you may also need system OpenGL / GLUT libraries:

```bash
sudo dnf install mesa-libGL mesa-libGLU freeglut-devel
```

### Ubuntu troubleshooting

| Problem | Fix |
| ------- | --- |
| `ensurepip is not available` when creating `.venv` | Install `python3-venv`, delete the partial `.venv` folder, and create it again |
| `error: externally-managed-environment` from `pip` | Activate `.venv` first; do not install into the system Python |
| `Missing OpenGL libraries (GLU / GLUT)` | Run the `sudo apt install` command from [Quick start](#quick-start) |
| The window does not open or draws wrongly on a Wayland session | Wayland normally works as is. If not, try X11 (XWayland): `PYGLFW_LIBRARY_VARIANT=x11 PYOPENGL_PLATFORM=x11 python main.py` |

---



## Application modes

The app has **nine logical chart states** derived from three runtime layers:


| Runtime field    | Values                                     |
| ---------------- | ------------------------------------------ |
| `App.mode`       | `NAVIGATE`, `TRACKERS`, `PLAYBACK`, `PICK` |
| `Recorder.state` | `IDLE`, `RECORDING`, `PLAYBACK`            |
| `FeaturePhase`   | `OFF`, `PRE`, `RUN`                        |


| #   | Chart state        | HUD label     | How to enter                                      |
| --- | ------------------ | ------------- | ------------------------------------------------- |
| 1   | `navigation`       | Navigate      | Default; exit pick/trackers/feature to return here |
| 2   | `record`           | Recording     | **R** from navigation                             |
| 3   | `playback`         | Playback      | **Ctrl+R** while recording (needs ≥1 bookmark)    |
| 4   | `playback/picking` | Playback pick | **P** during playback                             |
| 5   | `picking`          | Pick          | **P** from navigation                             |
| 6   | `trackers`         | Trackers      | **I** from navigation                             |
| 7   | `feature/pre`      | Feature       | **F** from navigation                             |
| 8   | `feature/pre_pick` | Feature pick  | **P** during feature PRE (needs ≥1 registered view) |
| 9   | `feature/run`      | Feature       | **Enter** from feature PRE (needs ≥4 landmarks)   |


The Global HUD row shows mode indicators (`I` trackers, `F` feature, `P` picking,
`R` recording) — highlighted when active; not clickable.

For enforcement details, rejection messages, and HUD chip text, see
[docs/state_controls.md](docs/state_controls.md).

---



## Controls

### Global controls

Available in all states unless a per-state table says otherwise.


| Control                       | Action                              |
| ----------------------------- | ----------------------------------- |
| **ESC**                       | Quit application                    |
| **Drone HUD button**          | Toggle Global View drone-angle snap |
| **Scroll** (over Global View) | Zoom orbit toward cursor            |
| **Home**                      | Reset Global View to auto-fit orbit |
| **O**                         | Toggle Camera View crosshair        |


Movement keys (when enabled): **W/S** forward/back, **A/D** strafe, **←/→** yaw,
**↑/↓** pitch, **PgUp/PgDn** vertical.

Movement is disabled in pick states (`picking`, `playback/picking`,
`feature/pre_pick`) and while the diff overlay is active — press **T** to toggle
diff off and move again.

### 1. Navigation (`navigation`)

**Movement:** enabled


| Key                         | Action                     |
| --------------------------- | -------------------------- |
| **WASD, arrows, PgUp/PgDn** | Camera movement            |
| **R**                       | Start recording → `record` |
| **P**                       | Enter pick → `picking`     |
| **I**                       | Enter trackers → `trackers` |
| **F**                       | Enter feature PRE → `feature/pre` |


### 2. Record (`record`)

**Movement:** enabled


| Key                         | Action                              |
| --------------------------- | ----------------------------------- |
| **WASD, arrows, PgUp/PgDn** | Camera movement                     |
| **R**                       | Stop recording → `navigation`       |
| **B**                       | Bookmark current camera pose        |
| **Ctrl+R**                  | Enter playback → `playback` (needs ≥1 bookmark) |


Pick, trackers, and feature modes are not available while recording.

### 3. Playback (`playback`)

**Movement:** disabled


| Key                         | Action                                |
| --------------------------- | ------------------------------------- |
| **←/→, PgUp/PgDn**          | Step bookmarked poses                 |
| **R**                       | Save picks, exit playback → `record`  |
| **P**                       | Enter playback pick → `playback/picking` |
| **C**                       | Compute pose (if picks exist)         |
| **T**                       | Toggle diff overlay (needs computed pose) |


### 4. Playback pick (`playback/picking`)

**Movement:** disabled


| Key                   | Action                                |
| --------------------- | ------------------------------------- |
| **Click Camera View** | Set 2D pick point                     |
| **Click Global View** | Complete 2D–3D pair                   |
| **C**                 | Compute pose from picks (needs ≥4)    |
| **X**                 | Clear picks for current playback pose |
| **T**                 | Toggle diff overlay                 |
| **P**                 | Save picks, exit pick → `playback`  |


Pose stepping is only available in `playback` — exit pick first (**P**).

### 5. Pick (`picking`)

**Movement:** disabled


| Key                   | Action                           |
| --------------------- | -------------------------------- |
| **Click Camera View** | Set 2D pick (yellow marker)      |
| **Click Global View** | Set matching 3D terrain point    |
| **C**                 | Compute pose from picks (needs ≥4) |
| **X**                 | Clear all picks                  |
| **T**                 | Toggle diff overlay              |
| **P**                 | Clear picks, exit → `navigation` |


### 6. Trackers (`trackers`)

**Movement:** enabled (moving clears tracker markers)


| Key                         | Action                             |
| --------------------------- | ---------------------------------- |
| **WASD, arrows, PgUp/PgDn** | Camera movement                    |
| **B**                       | Auto-pick spheres + PnP capture    |
| **N/M**                     | Step tracker captures forward/back |
| **T**                       | Toggle diff overlay                |
| **I**                       | Exit trackers → `navigation`       |


Entering record, playback, pick, or feature modes exits trackers automatically.

### 7. Feature PRE (`feature/pre`)

**Movement:** enabled


| Key                         | Action                                |
| --------------------------- | ------------------------------------- |
| **WASD, arrows, PgUp/PgDn** | Camera movement                       |
| **V**                       | Register reference view (SIFT detect) |
| **P**                       | Enter feature pick → `feature/pre_pick` |
| **Enter**                   | Advance to RUN → `feature/run` (needs ≥4 landmarks) |
| **F**                       | Save DB, exit feature → `navigation`  |


### 8. Feature PRE pick (`feature/pre_pick`)

**Movement:** disabled


| Key                   | Action                                        |
| --------------------- | --------------------------------------------- |
| **Click Camera View** | Snap to nearest SIFT keypoint                 |
| **Click Global View** | Map keypoint to 3D terrain landmark           |
| **N/M**               | Step registered reference views forward/back  |
| **P**                 | Exit pick → `feature/pre`                     |
| **F**                 | Save DB, exit feature → `navigation`          |


### 9. Feature RUN (`feature/run`)

**Movement:** enabled (moving clears review overlays)


| Key                         | Action                                       |
| --------------------------- | -------------------------------------------- |
| **WASD, arrows, PgUp/PgDn** | Camera movement                              |
| **B**                       | Descriptor match + PnP capture               |
| **N/M**                     | Step feature captures forward/back           |
| **T**                       | Toggle diff at capture pose                  |
| **F**                       | Save DB, clear captures, exit → `navigation` |


### State transitions

Mode-switch keys only (see per-state tables above for full controls).

```mermaid
stateDiagram-v2
    direction LR
    navigation --> record: R
    record --> navigation: R
    record --> playback: Ctrl+R
    playback --> record: R
    navigation --> picking: P
    picking --> navigation: P
    playback --> playback_picking: P
    playback_picking --> playback: P
    navigation --> trackers: I
    trackers --> navigation: I
    navigation --> feature_pre: F
    feature_pre --> feature_pre_pick: P
    feature_pre_pick --> feature_pre: P
    feature_pre --> feature_run: Enter
    feature_pre --> navigation: F
    feature_pre_pick --> navigation: F
    feature_run --> navigation: F
```

---



## Workflows



### Part A — Record and play back a path

1. Fly with the navigation keys above.
2. Press **R** to start recording.
3. Move to viewpoints and press **B** to bookmark each pose.
4. Press **Ctrl+R** to enter playback while still recording (it is rejected after
   **R** has stopped the recording).
5. Use **←/→** or **Page Up/Page Down** to step through poses.
6. Press **R** to return to record; press **R** again to stop recording and return to navigation.

The Global View shows a green path line and yellow markers for bookmarks.

### Part B — Pick points and estimate pose

1. From navigation, fly to a clear view of the terrain.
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

1. Start recording (**R**), bookmark poses (**B**), enter playback with **Ctrl+R**.
2. At a bookmarked pose, press **P** to enter `playback/picking` for that viewpoint.
3. Left-click 2D then 3D to pick correspondences; press **C** to compute pose. Picks and results are stored for the current pose.
4. Press **P** to return to `playback` — per-pose picks are saved. Step to another pose with **←/→**; the new pose shows its own picks (empty if none yet).
5. Step back to restore that pose's picks; add more or recompute as needed.
6. **X** clears picks for the current pose only (in `playback/picking`). **P** exits pick without clearing per-pose picks.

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

---



## Implementation documentation

| Document | Contents |
| -------- | -------- |
| [implementation_report.md](docs/implementation_report.md) | Submission report: layout, modules, workflows, libraries |
| [architecture.md](docs/architecture.md) | Subsystems, render loop, modes, how pieces connect |
| [code_flow_explanation.md](docs/code_flow_explanation.md) | Heightmap → mesh → rendering flow |
| [state_controls.md](docs/state_controls.md) | Per-state control matrix (9 chart states), enforcement |
| [picking_pose_flow.md](docs/picking_pose_flow.md) | Pick mode, FBO color picking, pose compute |
| [trackers_mode.md](docs/trackers_mode.md) | Automatic sphere correspondences, dual paths |
| [feature_matching_mode.md](docs/feature_matching_mode.md) | SIFT landmark map and runtime matching (Part D) |
| [playback_picks.md](docs/playback_picks.md) | Per-pose picking during playback |
| [modules.md](docs/modules.md) | Per-file responsibilities |
| [pose-estimation.md](docs/pose-estimation.md) | PnP math, coordinates, RANSAC, limitations |
| [heightmaps.md](docs/heightmaps.md) | RAW/PNG formats, generator, `maps/` samples |