"""
Flow-chart state model and validated transitions (see flow_chart.pdf).

Maps the three runtime layers (App.mode, Recorder.state, FeaturePhase) onto
nine logical chart states and enforces allowed keyboard transitions and
per-state controls.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING

from core.recorder import RecorderState
from utils.user_messages import notify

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
FEATURE_PRE_PICK = "feature/pre_pick"
FEATURE_RUN = "feature/run"

ALL_CHART_STATES = (
    NAVIGATION,
    RECORD,
    PLAYBACK,
    PLAYBACK_PICKING,
    PICKING,
    TRACKERS,
    FEATURE_PRE,
    FEATURE_PRE_PICK,
    FEATURE_RUN,
)


class TransitionAction(str, Enum):
    R = "r"
    CTRL_R = "ctrl_r"
    P = "p"
    I = "i"
    F = "f"
    ENTER = "enter"


class ControlAction(str, Enum):
    MOVEMENT = "movement"
    COMPUTE = "c"
    DIFF = "t"
    POSE_STEP = "pose_step"
    FEATURE_VIEW_STEP = "nm"
    REGISTER_VIEW = "v"
    MOUSE_PICK = "mouse_pick"
    CLEAR_PICKS = "x"
    BOOKMARK = "b"
    CROSSHAIR = "o"
    HOME = "home"


# Per-state allowed controls (beyond global ESC / Scroll / Home / Drone / O).
_ALLOWED_CONTROLS: dict[str, frozenset[ControlAction]] = {
    NAVIGATION: frozenset({
        ControlAction.MOVEMENT,
    }),
    RECORD: frozenset({
        ControlAction.MOVEMENT,
        ControlAction.BOOKMARK,
    }),
    PLAYBACK: frozenset({
        ControlAction.POSE_STEP,
        ControlAction.COMPUTE,
        ControlAction.DIFF,
    }),
    PLAYBACK_PICKING: frozenset({
        ControlAction.MOUSE_PICK,
        ControlAction.COMPUTE,
        ControlAction.CLEAR_PICKS,
        ControlAction.DIFF,
    }),
    PICKING: frozenset({
        ControlAction.MOUSE_PICK,
        ControlAction.COMPUTE,
        ControlAction.CLEAR_PICKS,
        ControlAction.DIFF,
    }),
    TRACKERS: frozenset({
        ControlAction.MOVEMENT,
        ControlAction.BOOKMARK,
        ControlAction.FEATURE_VIEW_STEP,
        ControlAction.COMPUTE,
        ControlAction.DIFF,
    }),
    FEATURE_PRE: frozenset({
        ControlAction.MOVEMENT,
        ControlAction.REGISTER_VIEW,
    }),
    FEATURE_PRE_PICK: frozenset({
        ControlAction.MOUSE_PICK,
        ControlAction.FEATURE_VIEW_STEP,
    }),
    FEATURE_RUN: frozenset({
        ControlAction.MOVEMENT,
        ControlAction.BOOKMARK,
        ControlAction.FEATURE_VIEW_STEP,
        ControlAction.DIFF,
    }),
}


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
        if mode == "PICK":
            return FEATURE_PRE_PICK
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


_CONTROL_LABELS = {
    ControlAction.MOVEMENT: "Movement",
    ControlAction.COMPUTE: "Compute pose (C)",
    ControlAction.DIFF: "Diff overlay (T)",
    ControlAction.POSE_STEP: "Pose stepping",
    ControlAction.FEATURE_VIEW_STEP: "View stepping (N/M)",
    ControlAction.REGISTER_VIEW: "Register view (V)",
    ControlAction.MOUSE_PICK: "Picking",
    ControlAction.CLEAR_PICKS: "Clear picks (X)",
    ControlAction.BOOKMARK: "Capture/bookmark (B)",
}


@dataclass(frozen=True)
class ControlContext:
    """Runtime snapshot for per-control precondition checks."""

    state: str
    recorder_state: str
    mode: str
    feature_phase: str
    has_computed_pose: bool = False
    at_true_view: bool = False
    has_tracker_captures: bool = False
    has_feature_captures: bool = False
    has_reference_views: bool = False
    show_diff: bool = False


def can_use_control(
    state: str,
    action: ControlAction,
) -> tuple[bool, str]:
    """Return (allowed, rejection_reason). reason is empty when allowed."""
    allowed = _ALLOWED_CONTROLS.get(state, frozenset())
    if action in allowed:
        return True, ""

    label = _CONTROL_LABELS.get(action, action.value)
    return False, f"[App] {label} is not available in {state}."


def evaluate_control(
    ctx: ControlContext,
    action: ControlAction,
) -> tuple[bool, str]:
    """State matrix + runtime preconditions. reason is empty when allowed."""
    allowed, reason = can_use_control(ctx.state, action)
    if not allowed:
        return False, reason

    if action == ControlAction.DIFF:
        if ctx.show_diff:
            return True, ""
        if not ctx.has_computed_pose or not ctx.at_true_view:
            return False, (
                "[App] Diff requires a calculated pose — use N/M to step "
                "a capture, or compute pose (C) while at the true view.")
        return True, ""

    if action == ControlAction.FEATURE_VIEW_STEP:
        if ctx.state == FEATURE_PRE_PICK:
            if not ctx.has_reference_views:
                return False, (
                    "[App] No saved reference views — press V to register one.")
            return True, ""
        if ctx.state == TRACKERS:
            if not ctx.has_tracker_captures:
                return False, (
                    "[App] No tracker captures yet — press B to capture first.")
            return True, ""
        if ctx.state == FEATURE_RUN:
            if not ctx.has_feature_captures:
                return False, (
                    "[App] No feature captures yet — press B to capture first.")
            return True, ""
        return True, ""

    if action == ControlAction.BOOKMARK:
        if ctx.state == RECORD:
            if ctx.recorder_state != RecorderState.RECORDING.name:
                return False, (
                    "[App] Bookmark (B) is only available while recording.")
            return True, ""
        if ctx.state == TRACKERS:
            if ctx.recorder_state != RecorderState.IDLE.name:
                return False, (
                    "[App] Tracker capture (B) requires an idle recorder.")
            if ctx.mode != "TRACKERS":
                return False, "[App] Tracker capture (B) requires Trackers mode."
            return True, ""
        if ctx.state == FEATURE_RUN:
            if ctx.recorder_state != RecorderState.IDLE.name:
                return False, (
                    "[App] Feature capture (B) requires an idle recorder.")
            if ctx.feature_phase != "RUN":
                return False, "[App] Feature capture (B) requires Feature RUN."
            return True, ""
        return True, ""

    return True, ""


def can_transition(
    state: str,
    action: TransitionAction,
    *,
    has_poses: bool = False,
    has_views: bool = False,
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
        if state == FEATURE_PRE:
            if has_views:
                return True, ""
            return False, (
                "[App] Register a reference view with V before mapping landmarks.")
        if state == FEATURE_PRE_PICK:
            return True, ""
        return False, f"[App] Cannot enter pick mode from {state}."

    if a == TransitionAction.I:
        if state in (NAVIGATION, TRACKERS):
            return True, ""
        return False, "[App] Trackers is only available from Navigation."

    if a == TransitionAction.F:
        if state in (NAVIGATION, FEATURE_PRE, FEATURE_PRE_PICK, FEATURE_RUN):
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
        state,
        action,
        has_poses=bool(app.recorder.poses),
        has_views=app.feature_map.view_count > 0,
    )
    if not allowed:
        notify(reason)
        return True

    if action == TransitionAction.R:
        if state == PLAYBACK:
            app._save_picks_for_pose(app.recorder.playback_index)
            app.picker.clear()
            app.feature_map.clear_pending()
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
            notify("[App] Pick mode OFF")
        elif state == PLAYBACK_PICKING:
            app._save_picks_for_pose(app.recorder.playback_index)
            app.mode = AppMode.PLAYBACK
            notify("[App] Pick mode OFF")
        elif state == PLAYBACK:
            app._exit_trackers_mode()
            app.mode = AppMode.PICK
            app.picker.true_camera = Camera()
            app.picker.true_camera.set_pose(app.camera.get_pose())
            app._load_picks_for_pose(app.recorder.playback_index)
            notify("[App] Playback pick ON — click Camera View (2D), "
                  "then Global View (3D).")
        elif state == FEATURE_PRE:
            app.mode = AppMode.PICK
            app._open_feature_view(max(0, app.feature_map.active_view_index))
            notify("[App] Feature pick ON — snap keypoint in Camera View, "
                  "then Global View (3D).")
        elif state == FEATURE_PRE_PICK:
            app.picker.clear()
            app.feature_map.clear_pending()
            app.mode = AppMode.NAVIGATE
            notify("[App] Feature pick OFF")
        else:
            app._exit_trackers_mode()
            app.mode = AppMode.PICK
            app.picker.clear()
            app.picker.true_camera = Camera()
            app.picker.true_camera.set_pose(app.camera.get_pose())
            notify("[App] Pick mode ON — click Camera View (2D), "
                  "then Global View (3D).")
        return True

    if action == TransitionAction.I:
        if state == TRACKERS:
            if app.renderer.show_diff:
                app.renderer.toggle_diff()
            app._show_tracker_markers = False
            app.mode = AppMode.NAVIGATE
            notify("[App] Trackers mode OFF")
        else:
            app.mode = AppMode.TRACKERS
            notify("[App] Trackers mode ON")
        return True

    if action == TransitionAction.F:
        if state == NAVIGATION:
            app._exit_trackers_mode()
            app._feature_phase = FeaturePhase.PRE
            app._feature_resumed = False
            app._load_feature_db_on_pre()
            notify("[App] Feature Mode PRE — V: register view, P: map landmarks.")
        elif state == FEATURE_PRE:
            app._save_feature_db()
            app._feature_phase = FeaturePhase.OFF
            notify("[App] Feature Mode OFF.")
        elif state == FEATURE_PRE_PICK:
            app._save_feature_db()
            app.picker.clear()
            app.feature_map.clear_pending()
            app.mode = AppMode.NAVIGATE
            app._feature_phase = FeaturePhase.OFF
            notify("[App] Feature Mode OFF.")
        else:
            app._save_feature_db()
            app.recorder.clear_feature_captures()
            app.picker.clear()
            app._show_tracker_markers = False
            app.feature_map.clear_pending()
            app._feature_reviewing = False
            app._feature_phase = FeaturePhase.OFF
            notify("[App] Feature Mode OFF.")
        return True

    if action == TransitionAction.ENTER:
        if not app._enter_feature_run():
            notify("[App] Staying in PRE — register ≥4 landmarks first.")
        return True

    return False
