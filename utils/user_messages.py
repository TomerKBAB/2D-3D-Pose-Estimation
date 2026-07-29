"""
User-facing feedback: terminal output plus a short-lived on-screen toast.
"""

import time

_DURATION = 2.0
_text: str | None = None
_expires_at: float = 0.0


def notify(text: str) -> None:
    """Print to terminal and show a center-screen popup for 2 seconds."""
    print(text)
    global _text, _expires_at
    _text = text
    _expires_at = time.time() + _DURATION


def current_message() -> str | None:
    """Return the active toast text, or None if expired."""
    if _text is None or time.time() >= _expires_at:
        return None
    return _text
