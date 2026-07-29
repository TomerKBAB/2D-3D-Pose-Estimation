"""
User-facing feedback: terminal output plus a short-lived on-screen toast.
"""

import time
from dataclasses import dataclass
from typing import Literal

ToastType = Literal["info", "success", "warning", "error"]

_BASE_DELAY_MS = 1500
_WORDS_PER_MINUTE = 200
_ACTION_BUFFER_MS = 1500
_MIN_DURATION_MS = 3000
_MAX_DURATION_MS = 8000

_text: str | None = None
_expires_at: float | None = None
_type: ToastType = "info"
_has_action: bool = False
_paused_for_hover: bool = False
_paused_for_focus: bool = False
_remaining_when_paused: float = 0.0


@dataclass
class ToastOptions:
    has_action: bool = False
    type: ToastType = "info"
    is_persistent: bool = False


def calculate_toast_duration(
    message: str,
    *,
    has_action: bool = False,
    type: ToastType = "info",
    is_persistent: bool = False,
) -> float | None:
    """Return auto-dismiss duration in seconds, or None if manual dismissal only."""
    if is_persistent or type == "error":
        return None

    words = message.strip().split()
    word_count = len(words)
    reading_time_ms = (word_count / _WORDS_PER_MINUTE) * 60 * 1000
    action_buffer_ms = _ACTION_BUFFER_MS if has_action else 0
    raw_ms = _BASE_DELAY_MS + reading_time_ms + action_buffer_ms
    clamped_ms = min(max(raw_ms, _MIN_DURATION_MS), _MAX_DURATION_MS)
    return clamped_ms / 1000.0


def _any_pause() -> bool:
    return _paused_for_hover or _paused_for_focus


def _clear() -> None:
    global _text, _expires_at, _type, _has_action
    global _paused_for_hover, _paused_for_focus, _remaining_when_paused
    _text = None
    _expires_at = None
    _type = "info"
    _has_action = False
    _paused_for_hover = False
    _paused_for_focus = False
    _remaining_when_paused = 0.0


def _enter_pause() -> None:
    global _remaining_when_paused
    if _text is None or _expires_at is None:
        return
    if not _any_pause():
        _remaining_when_paused = max(0.0, _expires_at - time.time())


def _maybe_resume() -> None:
    global _expires_at
    if _text is None or _expires_at is None:
        return
    if not _any_pause():
        _expires_at = time.time() + _remaining_when_paused


def notify(
    text: str,
    *,
    type: ToastType = "info",
    has_action: bool = False,
    is_persistent: bool = False,
) -> None:
    """Print to terminal and show a center-screen popup with dynamic auto-dismiss."""
    print(text)
    global _text, _expires_at, _type, _has_action
    global _paused_for_hover, _paused_for_focus
    _text = text
    _type = type
    _has_action = has_action
    _paused_for_hover = False
    _paused_for_focus = False
    duration = calculate_toast_duration(
        text, has_action=has_action, type=type, is_persistent=is_persistent)
    _expires_at = None if duration is None else time.time() + duration


def pause_toast() -> None:
    """Pause auto-dismiss while the cursor hovers over the toast."""
    global _paused_for_hover
    if _paused_for_hover:
        return
    _enter_pause()
    _paused_for_hover = True


def resume_toast() -> None:
    """Resume auto-dismiss after the cursor leaves the toast."""
    global _paused_for_hover
    if not _paused_for_hover:
        return
    _paused_for_hover = False
    _maybe_resume()


def set_focus_pause(paused: bool) -> None:
    """Pause or resume auto-dismiss when the window loses or gains focus."""
    global _paused_for_focus
    if paused == _paused_for_focus:
        return
    if paused:
        _enter_pause()
        _paused_for_focus = True
    else:
        _paused_for_focus = False
        _maybe_resume()


def dismiss_toast() -> None:
    """Clear the active toast (for manual dismissal of error/persistent messages)."""
    _clear()


def is_toast_persistent() -> bool:
    """True when the active toast has no auto-dismiss timer."""
    return _text is not None and _expires_at is None


def current_message() -> str | None:
    """Return the active toast text, or None if expired or dismissed."""
    if _text is None:
        return None
    if _expires_at is not None and not _any_pause() and time.time() >= _expires_at:
        _clear()
        return None
    return _text
