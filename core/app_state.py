"""
Flow-chart state model and validated transitions (see flow_chart.pdf).

Maps the three runtime layers (App.mode, Recorder.state, FeaturePhase) onto
eight logical chart states and enforces allowed keyboard transitions.
"""

from __future__ import annotations

from enum import Enum
from typing import TYPE_CHECKING

from core.recorder import RecorderState

if TYPE_CHECKING:
    from core.app import App

# Chart state identifiers (match flow_chart.pdf boxes)
NAVIGATION = "navigation"
RECORD = "record"
PLAYBACK = "playback"
PLAYBACK_PICKING = "playback/picking"
PICKING = "picking"
TRACKERS = "trackers"
FEATURE_PRE = "feature/pre"
FEATURE_RUN = "feature/run"


class TransitionAction(str, Enum):
    R = "r"
    CTRL_R = "ctrl_r"
    P = "p"
    I = "i"
    F = "f"
    ENTER = "enter"


def composite_state_from(
    mode: str,
    record_state: RecorderState | str,
    feature_phase: str,
) -> str:
    """Derive the flow-chart state from runtime fields."""
    if isinstance(record_state, RecorderState):
        rec = record_state.name
    else:
        rec = str(record_state)

    if feature_phase == "PRE":
        return FEATURE_PRE
    if feature_phase == "RUN":
        return FEATURE_RUN
    if mode == "TRACKERS":
        return TRACKERS
    if rec == "PLAYBACK" and mode == "PICK":
        return PLAYBACK_PICKING
    if rec == "PLAYBACK":
        return PLAYBACK
    if mode == "PICK" and rec == "IDLE" and feature_phase == "OFF":
        return PICKING
    if rec == "RECORDING":
        return RECORD
    return NAVIGATION


def composite_state(app: App) -> str:
    return composite_state_from(
        app.mode, app.recorder.state, app._feature_phase)


def can_transition(
    state: str,
    action: TransitionAction,
    *,
    has_poses: bool = False,
) -> tuple[bool, str]:
    """Return (allowed, rejection_reason). reason is empty when allowed."""
    a = action

    if a == TransitionAction.R:
        if state == NAVIGATION:
            return True, ""
        if state == RECORD:
            return True, ""
        if state == PLAYBACK:
            return True, ""
        return False, f"[App] Cannot record from {state} — exit that mode first."

    if a == TransitionAction.CTRL_R:
        if state != RECORD:
            return False, "[App] Ctrl+R playback is only available while recording."
        if not has_poses:
            return False, "[App] No poses to play back — bookmark with B first."
        return True, ""

    if a == TransitionAction.P:
        if state == NAVIGATION:
            return True, ""
        if state == PICKING:
            return True, ""
        if state == PLAYBACK:
            return True, ""
        if state == PLAYBACK_PICKING:
            return True, ""
        return False, f"[App] Cannot enter pick mode from {state}."

    if a == TransitionAction.I:
        if state in (NAVIGATION, TRACKERS):
            return True, ""
        return False, "[App] Trackers is only available from Navigation."

    if a == TransitionAction.F:
        if state in (NAVIGATION, FEATURE_PRE, FEATURE_RUN):
            return True, ""
        return False, f"[App] Cannot change feature mode from {state}."

    if a == TransitionAction.ENTER:
        if state == FEATURE_PRE:
            return True, ""
        return False, "[App] Enter only advances feature PRE to RUN."

    return False, f"[App] Unhandled transition {a} from {state}."


def apply_transition(app: App, action: TransitionAction) -> bool:
    """
    Apply a flow-chart transition. Returns True if the action was handled
    (including rejected attempts that printed a message).
    """
    from core.app import AppMode, Camera, FeaturePhase

    state = composite_state(app)
    allowed, reason = can_transition(
        state, action, has_poses=bool(app.recorder.poses))
    if not allowed:
        print(reason)
        return True

    if action == TransitionAction.R:
        if state == PLAYBACK:
            app._save_picks_for_pose(app.recorder.playback_index)
            app.recorder.exit_playback()
            app.mode = AppMode.NAVIGATE
            app.recorder.start_recording()
        elif state == RECORD:
            app.recorder.stop_recording()
        else:
            app._exit_trackers_mode()
            app.recorder.start_recording()
            app.mode = AppMode.NAVIGATE
        return True

    if action == TransitionAction.CTRL_R:
        app._exit_trackers_mode()
        app.recorder.enter_playback()
        if app.recorder.state == RecorderState.PLAYBACK:
            app.mode = AppMode.PLAYBACK
            if app.recorder.poses:
                app.camera.set_pose(app.recorder.poses[0])
                app._load_picks_for_pose(app.recorder.playback_index)
        return True

    if action == TransitionAction.P:
        if state == PICKING:
            app.picker.clear()
            app.feature_map.clear_pending()
            app.mode = AppMode.NAVIGATE
            print("[App] Pick mode OFF")
        elif state == PLAYBACK_PICKING:
            app._save_picks_for_pose(app.recorder.playback_index)
            app.mode = AppMode.PLAYBACK
            print("[App] Pick mode OFF")
        elif state == PLAYBACK:
            app._exit_trackers_mode()
            app.mode = AppMode.PICK
            app.picker.true_camera = Camera()
            app.picker.true_camera.set_pose(app.camera.get_pose())
            print("[App] Playback pick ON — click Camera View (2D), "
                  "then Global View (3D).")
        else:
            app._exit_trackers_mode()
            app.mode = AppMode.PICK
            app.picker.true_camera = Camera()
            app.picker.true_camera.set_pose(app.camera.get_pose())
            print("[App] Pick mode ON — click Camera View (2D), "
                  "then Global View (3D).")
        return True

    if action == TransitionAction.I:
        if state == TRACKERS:
            if app.renderer.show_diff:
                app.renderer.toggle_diff()
            app._show_tracker_markers = False
            app.mode = AppMode.NAVIGATE
            print("[App] Trackers mode OFF")
        else:
            app.mode = AppMode.TRACKERS
            print("[App] Trackers mode ON")
        return True

    if action == TransitionAction.F:
        if state == NAVIGATION:
            app._exit_trackers_mode()
            app._feature_phase = FeaturePhase.PRE
            app._feature_resumed = False
            app._load_feature_db_on_pre()
            print("[App] Feature Mode PRE — V: register view, P: map landmarks, "
                  "N/M: step saved views.")
        elif state == FEATURE_PRE:
            app._save_feature_db()
            app._feature_phase = FeaturePhase.OFF
            if app.mode == AppMode.PICK:
                app.picker.clear()
                app.feature_map.clear_pending()
                app.mode = AppMode.NAVIGATE
            print("[App] Feature Mode OFF.")
        else:
            app._save_feature_db()
            app.recorder.clear_feature_captures()
            app.picker.clear()
            app._show_tracker_markers = False
            app.feature_map.clear_pending()
            app._feature_reviewing = False
            app._feature_phase = FeaturePhase.OFF
            print("[App] Feature Mode OFF.")
        return True

    if action == TransitionAction.ENTER:
        if not app._enter_feature_run():
            print("[App] Staying in PRE — register ≥4 landmarks first.")
        return True

    return False
