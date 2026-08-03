# State Controls Reference

Per-state control matrix for the **9 chart states** defined in `flow_chart.pdf`
(see `[core/app_state.py](../core/app_state.py)` for implementation). This document
describes **desired controls within each state** — movement, picking, capture, diff,
view, and mode toggles.

Enforcement is implemented in `core/app.py` / `core/app_state.py` via
`evaluate_control()` (state matrix + runtime preconditions).

Related docs: [architecture.md](architecture.md),
[user-facing controls in README](../README.md#controls),
[picking_pose_flow.md](picking_pose_flow.md), [trackers_mode.md](trackers_mode.md),
[feature_matching_mode.md](feature_matching_mode.md).

This document is the **enforcement/developer reference** (rejection messages, HUD
chip text, `evaluate_control()` matrix). The README provides the user-facing
summary aligned with these nine chart states.

---



## Chart states vs runtime layers

Three runtime fields map onto nine logical chart states via `composite_state_from()`:


| Runtime field    | Values                                     |
| ---------------- | ------------------------------------------ |
| `App.mode`       | `NAVIGATE`, `TRACKERS`, `PLAYBACK`, `PICK` |
| `Recorder.state` | `IDLE`, `RECORDING`, `PLAYBACK`            |
| `FeaturePhase`   | `OFF`, `PRE`, `RUN`                        |



| #   | Chart state ID     | HUD label     | Derived when (desired)                          |
| --- | ------------------ | ------------- | ----------------------------------------------- |
| 1   | `navigation`       | Navigate      | Default: navigate + idle recorder + feature off |
| 2   | `record`           | Recording     | `Recorder.state == RECORDING`                   |
| 3   | `playback`         | Playback      | Playback active, not in pick                    |
| 4   | `playback/picking` | Playback pick | Playback + `App.mode == PICK`                   |
| 5   | `picking`          | Pick          | Pick mode, idle recorder, feature off           |
| 6   | `trackers`         | Trackers      | `App.mode == TRACKERS`                          |
| 7   | `feature/pre`      | Feature       | `FeaturePhase == PRE` and `App.mode != PICK`    |
| 8   | `feature/pre_pick` | Feature pick  | `FeaturePhase == PRE` and `App.mode == PICK`    |
| 9   | `feature/run`      | Feature       | `FeaturePhase == RUN`                           |


Feature PRE landmark mapping is a separate chart state:

```
feature/pre  --P-->  feature/pre_pick  --P-->  feature/pre
```

---



## Enforcement layers

```mermaid
flowchart TB
  subgraph enforcement [Enforcement layers]
    CT["can_transition() — mode-switch keys"]
    HK["_handle_held_keys() — movement gate"]
    EC["evaluate_control() — per-key gates + preconditions"]
  end
  Input["Keyboard / Mouse / HUD"] --> PP["_handle_press() / on_mouse_button()"]
  PP --> CT
  PP --> EC
  PP --> HK
```



1. `can_transition()` (`core/app_state.py`) — mode-switch keys routed through
  `apply_transition()`: **R**, **Ctrl+R**, **P**, **I**, **F**, **Enter**.
   Rejected transitions print a message and return without changing state.
2. `_handle_held_keys()` (`core/app.py`) — continuous movement blocked when:
  - `App.mode` is `PLAYBACK` or `PICK`
  - `renderer.show_diff` is `True` (status bar: `[DIFF ON — press T to move]`)
3. **Per-key handlers** (`_handle_press()`, `on_mouse_button()`) — call
  `evaluate_control()` via `_check_control()` for contextual actions (**B**, **V**,
  **N/M**, **T**, **C**, **X**), playback stepping, and mouse picks.

---



## Global controls

Available in all states unless a per-state table says otherwise.


| Control                       | Action                              | Enforced? | Notes                                                                                          |
| ----------------------------- | ----------------------------------- | --------- | ---------------------------------------------------------------------------------------------- |
| **ESC**                       | Quit application                    | no gate   | Always available                                                                               |
| **Drone HUD button**          | Toggle Global View drone-angle snap | no gate   | Only clickable HUD control; any drone movement auto-exits drone mode                           |
| **Scroll** (over Global View) | Zoom orbit toward cursor            | no gate   | Requires cursor over left 3D viewport                                                          |
| **Home**                      | Reset Global View to auto-fit orbit | no gate   | Clears drone-angle mode and zoom                                                               |
| **Global HUD row**            | Display-only mode indicators        | n/a       | `I trackers`, `F feature`, `P picking`, `R recording` — highlighted when active; not clickable |


Movement keys (when enabled): **W/S** forward/back, **A/D** strafe, **←/→** yaw,
**↑/↓** pitch, **PgUp/PgDn** vertical.

> **Q/E** strafe keys are no longer supported.

---



## 1. `navigation`

**Movement:** enabled

**HUD mode chip:** Navigate — `WASD move  arrows yaw/pitch  PgUp/PgDn up/down`


| Control                       | Action                            | Enforced? | Notes                                                  |
| ----------------------------- | --------------------------------- | --------- | ------------------------------------------------------ |
| **WASD, arrows, PgUp/PgDn**   | Camera movement                   | yes       | Via `_handle_held_keys`                                |
| **R**                         | Start recording → `record`        | yes       | `can_transition`                                       |
| **Ctrl+R**                    | Rejected                          | yes       | `"Ctrl+R playback is only available while recording."` |
| **P**                         | Enter pick → `picking`            | yes       | `can_transition`                                       |
| **I**                         | Enter trackers → `trackers`       | yes       | `can_transition`                                       |
| **F**                         | Enter feature PRE → `feature/pre` | yes       | `can_transition`                                       |
| **B**                         | Rejected                          | yes       | `evaluate_control` — capture/bookmark not in navigation |
| **Enter**                     | Rejected                          | yes       | `"Enter only advances feature PRE to RUN."`            |
| **C**                         | Rejected                          | yes       | `evaluate_control`                                     |
| **T**                         | Rejected                          | yes       | `evaluate_control`                                     |
| **O**                         | Toggle Camera View crosshair      | no        | Always available                                       |
| **N/M**                       | Rejected                          | yes       | `evaluate_control`                                     |
| **Scroll / Home / Drone btn** | Global view controls              | no        | Always available                                       |


---



## 2. `record`

**Movement:** enabled (`App.mode` stays `NAVIGATE` while recording)

**HUD mode chip:** Recording — `WASD move …  B bookmark  Ctrl+R playback`

C/T are rejected during recording — pose compute and diff belong in the playback
workflow (`playback`, `playback/picking`), not while actively recording.


| Control                       | Action                        | Enforced?     | Notes                                           |
| ----------------------------- | ----------------------------- | ------------- | ----------------------------------------------- |
| **WASD, arrows, PgUp/PgDn**   | Camera movement               | yes           | Same as navigation                              |
| **R**                         | Stop recording → `navigation` | yes           | `can_transition`                                |
| **B**                         | Bookmark current camera pose  | yes           | Gated by `RecorderState.RECORDING`              |
| **Ctrl+R**                    | Enter playback → `playback`   | yes           | Requires ≥1 bookmark; `has_poses` check         |
| **P**                         | Rejected                      | yes           | `"Cannot enter pick mode from record."`         |
| **I**                         | Rejected                      | yes           | `"Trackers is only available from Navigation."` |
| **F**                         | Rejected                      | yes           | `"Cannot change feature mode from record."`     |
| **Enter**                     | Rejected                      | yes           | `"Enter only advances feature PRE to RUN."`     |
| **C**                         | Rejected                      | yes | No picking during recording                     |
| **T**                         | Rejected                      | yes | Diff only meaningful after playback picking     |
| **O**                         | Toggle crosshair              | no            | Always available                                |
| **N/M**                       | Rejected                      | yes | No feature/trackers context in record           |
| **Scroll / Home / Drone btn** | Global view controls          | no            | Always available                                |


---



## 3. `playback`

**Movement:** disabled (`App.mode == PLAYBACK`)

Post-recording pose review happens here — **C** and **T** are available once picks
and a computed pose exist.

**HUD mode chip:** Playback — `←/→ step  PgUp/PgDn step  P pick  r → Record`


| Control                       | Action                                                | Enforced? | Notes                                                  |
| ----------------------------- | ----------------------------------------------------- | --------- | ------------------------------------------------------ |
| **WASD, arrows, PgUp/PgDn**   | No movement                                           | yes       | `_handle_held_keys` early return                       |
| **←/→, PgUp/PgDn**            | Step bookmarked poses                                 | yes       | Saves/loads per-pose picks on step                     |
| **R**                         | Save picks, exit playback, start recording → `record` | yes       | `apply_transition`                                     |
| **P**                         | Enter playback pick → `playback/picking`              | yes       | `can_transition`                                       |
| **I**                         | Rejected                                              | yes       | `"Trackers is only available from Navigation."`        |
| **F**                         | Rejected                                              | yes       | `"Cannot change feature mode from playback."`          |
| **Ctrl+R**                    | Rejected                                              | yes       | `"Ctrl+R playback is only available while recording."` |
| **Enter**                     | Rejected                                              | yes       | `"Enter only advances feature PRE to RUN."`            |
| **N/M**                       | No-op                                                 | yes       | Blocked when `recorder.state == PLAYBACK`              |
| **C**                         | Compute pose (if picks exist)                         | yes       | Post-recording pose review                             |
| **T**                         | Toggle diff overlay                                   | yes       | `evaluate_control` — needs computed pose at true view; toggle-off always allowed |
| **O**                         | Toggle crosshair                                      | no        | Always available                                       |
| **Scroll / Home / Drone btn** | Global view controls                                  | no        | Always available                                       |


---



## 4. `playback/picking`

**Movement:** disabled (`App.mode == PICK`)

**HUD mode chip:** Playback pick — `click 2D  click 3D  C compute  X clear  T diff  P back to playback`


| Control                       | Action                                | Enforced?     | Notes                                                           |
| ----------------------------- | ------------------------------------- | ------------- | --------------------------------------------------------------- |
| **WASD, arrows, PgUp/PgDn**   | No movement                           | yes           | `_handle_held_keys` early return                                |
| **Click Camera View**         | Set 2D pick point                     | yes           | `mode == PICK` in `on_mouse_button`                             |
| **Click Global View**         | Complete 2D–3D pair                   | yes           | Same gate                                                       |
| **C**                         | Compute pose from picks               | yes           | Needs ≥4 picks                                                  |
| **X**                         | Clear picks for current playback pose | yes       | State gate + playback branch in handler                         |
| **T**                         | Toggle diff overlay                   | yes       | `evaluate_control` — needs computed pose at true view           |
| **O**                         | Toggle Camera View crosshair          | no            | Always available                                                |
| **P**                         | Save picks, exit pick → `playback`    | yes           | `can_transition`                                                |
| **←/→, PgUp/PgDn**            | Rejected                              | yes | Pose stepping only in `playback` — exit pick first (**P**)      |
| **R**                         | Rejected                              | yes           | `"Cannot record from playback/picking — exit that mode first."` |
| **I, F, Ctrl+R, Enter**       | Rejected                              | yes           | Via `can_transition`                                            |
| **N/M**                       | No-op                                 | yes           | Blocked in playback                                             |
| **Scroll / Home / Drone btn** | Global view controls                  | no            | Always available                                                |


---



## 5. `picking`

**Movement:** disabled (`App.mode == PICK`)

**HUD mode chip:** Pick — `click 2D  click 3D  C compute  X clear  T diff  P off`


| Control                       | Action                            | Enforced? | Notes                                                  |
| ----------------------------- | --------------------------------- | --------- | ------------------------------------------------------ |
| **WASD, arrows, PgUp/PgDn**   | No movement                       | yes       | `_handle_held_keys` early return                       |
| **Click Camera View**         | Set 2D pick (yellow marker)       | yes       | FBO color pick flow                                    |
| **Click Global View**         | Set matching 3D terrain point     | yes       | Completes correspondence pair                          |
| **C**                         | Compute pose from picks           | yes       | State gate; ≥4 picks enforced in `picker.compute_pose()`       |
| **X**                         | Clear all picks + feature pending | yes       | State gate + non-playback branch in handler                    |
| **T**                         | Toggle diff overlay               | yes       | `evaluate_control` — needs computed pose at true view          |
| **O**                         | Toggle Camera View crosshair      | no        | Always available                                       |
| **P**                         | Clear picks, exit → `navigation`  | yes       | `can_transition`                                       |
| **R**                         | Rejected                          | yes       | `"Cannot record from picking — exit that mode first."` |
| **I**                         | Rejected                          | yes       | `"Trackers is only available from Navigation."`        |
| **F**                         | Rejected                          | yes       | `"Cannot change feature mode from picking."`           |
| **Ctrl+R, Enter**             | Rejected                          | yes       | Via `can_transition`                                   |
| **N/M**                       | Rejected                          | yes       | `evaluate_control`                                     |
| **Scroll / Home / Drone btn** | Global view controls              | no        | Always available                                       |


---



## 6. `trackers`

**Movement:** enabled

**HUD mode chip:** Trackers — `WASD move  B capture  C compute  N/M step  T diff  I off`


| Control                       | Action                             | Enforced? | Notes                                                   |
| ----------------------------- | ---------------------------------- | --------- | ------------------------------------------------------- |
| **WASD, arrows, PgUp/PgDn**   | Camera movement                    | yes       | Via `_handle_held_keys`; clears tracker markers on move |
| **B**                         | Auto-pick spheres + PnP capture    | yes       | `mode == TRACKERS` + idle recorder                      |
| **N/M**                       | Step tracker captures forward/back | yes       | `evaluate_control` — requires existing tracker captures       |
| **C**                         | Compute pose (manual picks)        | yes       | `evaluate_control`                                            |
| **T**                         | Toggle diff overlay                | yes       | `evaluate_control` — needs computed pose at true view           |
| **I**                         | Exit trackers → `navigation`       | yes       | Also turns off diff and tracker markers                 |
| **R**                         | Rejected                           | yes       | `"Cannot record from trackers — exit that mode first."` |
| **F**                         | Rejected                           | yes       | `"Cannot change feature mode from trackers."`           |
| **P**                         | Rejected                           | yes       | `"Cannot enter pick mode from trackers."`               |
| **Ctrl+R, Enter**             | Rejected                           | yes       | Via `can_transition`                                    |
| **O**                         | Toggle crosshair                   | no        | Always available                                        |
| **Scroll / Home / Drone btn** | Global view controls               | no        | Always available                                        |


Entering record, playback, pick, or feature modes auto-exits trackers via
`_exit_trackers_mode()`.

---



## 7. `feature/pre`

**Movement:** enabled

**HUD mode chip (desired):** Feature — `V ref view  N/M views  Enter → run  P map landmark  F off`


| Control                       | Action                                | Enforced?     | Notes                                                      |
| ----------------------------- | ------------------------------------- | ------------- | ---------------------------------------------------------- |
| **WASD, arrows, PgUp/PgDn**   | Camera movement                       | yes           | Via `_handle_held_keys`                                    |
| **V**                         | Register reference view (SIFT detect) | yes           | Gated: `FeaturePhase.PRE`                                  |
| **N/M**                       | Rejected                              | yes           | `evaluate_control`                                         |
| **Enter**                     | Advance to RUN → `feature/run`        | yes           | Requires ≥4 landmarks                                      |
| **P**                         | Enter feature/pre_pick                | yes           | `can_transition` — requires ≥1 registered view               |
| **F**                         | Save DB, exit feature → `navigation`  | yes           | `can_transition`                                           |
| **Click Camera View**         | Rejected                              | yes | Picking only in `feature/pre_pick`                         |
| **Click Global View**         | Rejected                              | yes | Picking only in `feature/pre_pick`                         |
| **C**                         | Rejected                              | yes | Not a pose-compute workflow state                          |
| **T**                         | Rejected                              | yes | Not a diff workflow state                                  |
| **B**                         | Rejected                              | yes           | `evaluate_control` — capture only in RUN                   |
| **R**                         | Rejected                              | yes           | `"Cannot record from feature/pre — exit that mode first."` |
| **I**                         | Rejected                              | yes           | `"Trackers is only available from Navigation."`            |
| **Ctrl+R**                    | Rejected                              | yes           | `"Ctrl+R playback is only available while recording."`     |
| **O**                         | Toggle crosshair                      | no            | Always available                                           |
| **Scroll / Home / Drone btn** | Global view controls                  | no            | Always available                                           |


---



## 8. `feature/pre_pick`

**Movement:** disabled (`App.mode == PICK`)

**HUD mode chip (desired):** Feature pick — `click 2D  click 3D`  


| Control                       | Action                                        | Enforced?     | Notes                                                           |
| ----------------------------- | --------------------------------------------- | ------------- | --------------------------------------------------------------- |
| **WASD, arrows, PgUp/PgDn**   | Rejected                                      | yes           | `evaluate_control` — movement blocked in pick mode           |
| **Click Camera View**         | Snap to nearest SIFT keypoint                 | yes           | `mode == PICK` in `on_mouse_button`                             |
| **Click Global View**         | Map keypoint to 3D terrain landmark           | yes           | Same gate                                                       |
| **P**                         | Transition to feature/pre                     | yes           | `can_transition`                                             |
| **F**                         | Save DB, exit feature → `navigation`          | yes           | `can_transition`                                                |
| **V**                         | Rejected                                      | yes | Register views only in `feature/pre`                            |
| **N/M**                       | Move to next / prev registered reference view | yes           | `evaluate_control` — requires reference views                |
| **Enter**                     | Rejected                                      | yes           | Exit pick to `feature/pre` first — Enter only from `feature/pre` |
| **C**                         | Rejected                                      | yes | Landmark mapping, not pose compute                              |
| **T**                         | Rejected                                      | yes | Not a diff workflow state                                       |
| **B**                         | Rejected                                      | yes | Feature capture only in RUN                                     |
| **R**                         | Rejected                                      | yes           | `"Cannot record from feature/pre_pick — exit that mode first."` |
| **I**                         | Rejected                                      | yes           | `"Trackers is only available from Navigation."`                 |
| **Ctrl+R**                    | Rejected                                      | yes           | `"Ctrl+R playback is only available while recording."`          |
| **O**                         | Toggle crosshair                              | no            | Always available                                                |
| **Scroll / Home / Drone btn** | Global view controls                          | no            | Always available                                                |


---



## 9. `feature/run`

**Movement:** enabled (moving clears review overlays and computed pose in RUN)

**HUD mode chip:** Feature — `B capture  N/M step  T diff  F off`


| Control                       | Action                                       | Enforced? | Notes                                                      |
| ----------------------------- | -------------------------------------------- | --------- | ---------------------------------------------------------- |
| **WASD, arrows, PgUp/PgDn**   | Camera movement                              | yes       | Clears review state on move                                |
| **B**                         | Descriptor match + PnP capture               | yes       | Idle recorder + `FeaturePhase.RUN`                         |
| **N/M**                       | Step feature captures                        | yes       | `evaluate_control` — requires existing feature captures        |
| **T**                         | Toggle diff at capture pose                  | yes       | `evaluate_control` — needs computed pose at true view         |
| **F**                         | Save DB, clear captures, exit → `navigation` | yes       | `can_transition`                                           |
| **P**                         | Rejected                                     | yes       | `"Cannot enter pick mode from feature/run."`               |
| **R**                         | Rejected                                     | yes       | `"Cannot record from feature/run — exit that mode first."` |
| **I**                         | Rejected                                     | yes       | `"Trackers is only available from Navigation."`            |
| **Ctrl+R, Enter**             | Rejected                                     | yes       | Via `can_transition`                                       |
| **C**                         | Rejected                                     | yes       | Not a pose-compute workflow state                            |
| **O**                         | Toggle crosshair                             | no        | Always available                                           |
| **Scroll / Home / Drone btn** | Global view controls                         | no        | Always available                                           |


If `App.mode == PICK` during capture attempt, prints
`"Exit pick mode before feature capture"`.

---



## Enforcement implementation

Per-state controls are enforced via `evaluate_control()` in `core/app_state.py`
(state matrix + runtime preconditions) and mode transitions via `can_transition()` /
`apply_transition()`. Input handlers in `core/app.py` build a `ControlContext` via
`_build_control_context()` and call `_check_control()` before executing actions.

Global movement uses **WASD + A/D + arrows + PgUp/PgDn** only (Q/E and comma/period
removed). Movement is also blocked while the diff overlay is active.


---



## State transition diagram

Mode-switch keys only (see per-state tables for full controls).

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



## Source files


| File                | Role                                                                                |
| ------------------- | ----------------------------------------------------------------------------------- |
| `core/app_state.py` | Chart state IDs, `composite_state_from()`, `can_transition()`, `apply_transition()`, `evaluate_control()` |
| `core/app.py`       | Input routing, movement gates, pick/capture logic                                   |
| `ui/renderer.py`    | HUD hints per state, drone button, crosshair, diff overlay                          |


