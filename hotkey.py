"""Global keyboard shortcut (default Ctrl+Alt+J) to talk to VIRA or cut it off.

Uses the Windows RegisterHotKey API, so no extra packages and no key logging:
Windows only tells us when that one combination is pressed. Set it with
'hotkey:' in config.yaml (e.g. "ctrl+alt+j", "win+shift+space"; "" turns it off).
"""

from __future__ import annotations

import ctypes
import logging
import sys
import threading
from ctypes import wintypes
from typing import Callable

log = logging.getLogger("vira.hotkey")

MODS = {"alt": 0x1, "ctrl": 0x2, "control": 0x2, "shift": 0x4, "win": 0x8}
_MOD_NOREPEAT = 0x4000
NAMED_KEYS = {
    "space": 0x20, "enter": 0x0D, "tab": 0x09, "esc": 0x1B, "insert": 0x2D, "home": 0x24,
    "end": 0x23, "pause": 0x13, "pageup": 0x21, "pagedown": 0x22,
    **{f"f{i}": 0x6F + i for i in range(1, 25)},
}


def parse(combo: str) -> tuple[int, int]:
    """'ctrl+alt+space' -> (modifier flags, virtual-key code). Raises ValueError if invalid."""
    parts = [p.strip().lower() for p in combo.split("+") if p.strip()]
    if not parts:
        raise ValueError("empty hotkey")
    *mods, key = parts
    flags = 0
    for m in mods:
        if m not in MODS:
            raise ValueError(f"unknown modifier {m!r} (use ctrl, alt, shift, win)")
        flags |= MODS[m]
    if key in NAMED_KEYS:
        vk = NAMED_KEYS[key]
    elif len(key) == 1 and key.isalnum():
        vk = ord(key.upper())
    else:
        raise ValueError(f"unknown key {key!r}")
    if not flags:
        raise ValueError("a hotkey needs at least one of ctrl, alt, shift, win")
    return flags, vk


def start(combo: str, on_press: Callable[[], None]) -> bool:
    """Listen for combo on a background thread. False (with a logged reason) if unavailable."""
    if not combo:
        log.info("Hotkey off (hotkey is empty in config.yaml).")
        return False
    if sys.platform != "win32":
        log.info("Hotkey is Windows-only; skipping.")
        return False
    try:
        flags, vk = parse(combo)
    except ValueError as e:
        log.warning("Hotkey %r ignored: %s", combo, e)
        return False
    ready = threading.Event()
    ok = [False]

    def run() -> None:
        user32 = ctypes.windll.user32
        if not user32.RegisterHotKey(None, 1, flags | _MOD_NOREPEAT, vk):
            log.warning("Hotkey %s is taken by another app; pick another in config.yaml.", combo)
            ready.set()
            return
        ok[0] = True
        ready.set()
        msg = wintypes.MSG()
        while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
            if msg.message == 0x0312:  # WM_HOTKEY
                threading.Thread(target=_safe, args=(on_press,), daemon=True).start()

    threading.Thread(target=run, name="hotkey", daemon=True).start()
    ready.wait(2.0)
    if ok[0]:
        log.info("Hotkey on: press %s to talk (or to interrupt VIRA).", combo)
    return ok[0]


def _safe(fn: Callable[[], None]) -> None:
    try:
        fn()
    except Exception:
        log.exception("Hotkey handler failed.")
