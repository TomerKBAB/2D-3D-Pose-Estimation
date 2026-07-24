# Per-Pose Picking During Playback

During playback, each bookmarked camera pose can have its own set of 2D–3D
correspondences and computed pose estimate. Picks are stored in memory for the
session (not written to disk).

## Workflow

1. Press **R** to start recording, bookmark poses with **B**, then press **Ctrl+R** while still recording to enter playback.
2. Step to a bookmark with **←/→** or **Page Up/Page Down**.
3. Press **P** to enter playback picking at the current pose.
4. Pick 2D (Camera View) then 3D (Global View) pairs; press **C** to compute pose.
5. Step to another pose — the HUD shows that pose's pick count; previous picks
   are saved automatically.
6. Step back — the earlier pose's picks (and computed camera glyph) are restored.
7. Press **P** to leave playback picking; per-pose picks are kept.
8. Press **R** to return to Record, then **R** again to reach Navigation. Per-pose data remains for the session.

## Behavior

| Action | Effect |
|--------|--------|
| Step between poses (playback) | Save current picks → load target pose picks |
| Enter playback | Load picks for pose 1 |
| Exit playback | Save picks for current pose |
| **P** off while in playback | Save picks for current pose; return to PLAYBACK mode |
| **P** off while navigating | Clear all picks (unchanged from before) |
| **X** during playback | Clear picks for current pose only |
| **X** while navigating | Clear all picks |

## Implementation

- [`App`](../core/app.py) holds `_picks_per_pose: dict[int, dict]` keyed by
  playback index.
- [`Picker.snapshot()` / `restore()`](../picking/picker.py) deep-copy picks,
  trackers, pending 2D point, true/computed cameras, and PnP results.
- Arrow keys step poses whenever `RecorderState.PLAYBACK` is active, including
  while `AppMode.PICK` is on, so you can pick at multiple viewpoints without
  leaving pick mode.

## HUD

When in playback, the status bar shows `Pose: N/M` (current bookmark index and
total) alongside the pick count.
