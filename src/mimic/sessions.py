"""Stay signed in: the browser session (cookies, local storage) of each form, kept on this
computer only, so a run opens the app already signed in, as the person was when teaching.

~/.mimic/sessions/<form>.json, readable by this user only. "Forget" deletes it.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

from mimic.config import get_settings


def session_path(name: str) -> Path:
    safe = re.sub(r"[^\w-]", "_", name)[:100] or "form"
    return Path(get_settings().mimic_home) / "sessions" / f"{safe}.json"


def load(name: str) -> str | None:
    """The saved session to open a browser context with, if there is one."""
    path = session_path(name)
    return str(path) if path.exists() else None


def save(context, name: str) -> bool:
    """Keep the context's sign-in for next time. Never fails a run."""
    path = session_path(name)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        context.storage_state(path=str(path))
        os.chmod(path, 0o600)  # cookies: this user only
        return True
    except Exception:  # noqa: BLE001
        return False


def forget(name: str) -> bool:
    path = session_path(name)
    if path.exists():
        path.unlink()
        return True
    return False
