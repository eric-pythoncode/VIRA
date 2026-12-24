"""Windows Core Audio (pycaw): silent volume control, default-mic changes.

    set_master(40)     exact system volume, no key presses / volume pop-up
    set_app("spotify", 30)
    default_mic_id()   changes when you plug in a headset or switch Bluetooth earbuds

All COM work happens on one worker thread (COM objects belong to the thread
that made them), so callers on any thread just queue a request. Without pycaw
everything here is a no-op that returns None/False and callers fall back.
"""

from __future__ import annotations

import logging
import os
import queue
import threading
from concurrent.futures import Future
from typing import Any, Callable

log = logging.getLogger("vira.audio")

_q: queue.Queue[tuple[Callable[[], Any], Future]] = queue.Queue()
_worker: threading.Thread | None = None
_worker_lock = threading.Lock()
_available: bool | None = None


def available() -> bool:
    global _available
    if _available is None:
        try:
            import pycaw.pycaw  # noqa: F401

            _available = True
        except Exception as e:
            log.info("Exact volume control off (pip install pycaw): %s", e)
            _available = False
    return _available


def _run_worker() -> None:
    import comtypes

    comtypes.CoInitialize()
    while True:
        fn, fut = _q.get()
        if fut.set_running_or_notify_cancel():
            try:
                fut.set_result(fn())
            except Exception as e:
                fut.set_exception(e)


def _submit(fn: Callable[[], Any]) -> Future | None:
    global _worker
    if not available():
        return None
    with _worker_lock:
        if _worker is None:
            _worker = threading.Thread(target=_run_worker, name="winaudio", daemon=True)
            _worker.start()
    fut: Future = Future()
    _q.put((fn, fut))
    return fut


def _call(fn: Callable[[], Any], timeout: float = 3.0, default: Any = None) -> Any:
    fut = _submit(fn)
    if fut is None:
        return default
    try:
        return fut.result(timeout)
    except Exception as e:
        log.debug("Audio call failed: %s", e)
        return default


def _sessions():
    from pycaw.pycaw import AudioUtilities

    me = os.getpid()
    for s in AudioUtilities.GetAllSessions():
        if s.ProcessId and s.ProcessId != me:
            yield s


# --- volume --------------------------------------------------------------------
def _endpoint():
    from pycaw.pycaw import AudioUtilities

    return AudioUtilities.GetSpeakers().EndpointVolume


def get_master() -> int | None:
    v = _call(lambda: _endpoint().GetMasterVolumeLevelScalar())
    return None if v is None else round(float(v) * 100)


def set_master(percent: float) -> bool:
    pct = max(0.0, min(100.0, float(percent)))

    def run() -> bool:
        ep = _endpoint()
        ep.SetMasterVolumeLevelScalar(pct / 100.0, None)
        if pct > 0 and ep.GetMute():
            ep.SetMute(0, None)
        return True

    return bool(_call(run, default=False))


def toggle_mute() -> bool | None:
    """Toggle system mute. Returns the new muted state, or None if unavailable."""

    def run() -> bool:
        ep = _endpoint()
        new = not bool(ep.GetMute())
        ep.SetMute(int(new), None)
        return new

    return _call(run)


def _match(app: str):
    needle = app.lower().strip().removesuffix(".exe")
    out = []
    for s in _sessions():
        try:
            name = (s.Process.name() if s.Process else "").lower().removesuffix(".exe")
        except Exception:
            continue
        if needle and needle in name:
            out.append((name, s))
    return out


def set_app(app: str, percent: float | None = None, mute: bool | None = None) -> list[str]:
    """Set one app's volume and/or mute ("chrome", "spotify"). Returns the matched app names."""

    def run() -> list[str]:
        names = []
        for name, s in _match(app):
            vol = s.SimpleAudioVolume
            if percent is not None:
                vol.SetMasterVolume(max(0.0, min(1.0, float(percent) / 100.0)), None)
            if mute is not None:
                vol.SetMute(int(mute), None)
            names.append(name)
        return sorted(set(names))

    return _call(run, default=[]) or []


def adjust_app(app: str, delta: float) -> list[str]:
    def run() -> list[str]:
        names = []
        for name, s in _match(app):
            vol = s.SimpleAudioVolume
            vol.SetMasterVolume(max(0.0, min(1.0, float(vol.GetMasterVolume()) + delta / 100.0)), None)
            names.append(name)
        return sorted(set(names))

    return _call(run, default=[]) or []


def toggle_app_mute(app: str) -> list[str]:
    def run() -> list[str]:
        names = []
        for name, s in _match(app):
            vol = s.SimpleAudioVolume
            vol.SetMute(int(not vol.GetMute()), None)
            names.append(name)
        return sorted(set(names))

    return _call(run, default=[]) or []


# --- microphone ------------------------------------------------------------------
def default_mic_id() -> str | None:
    """Id of Windows' default recording device (None if unknown)."""

    def run() -> str | None:
        from pycaw.pycaw import AudioUtilities

        dev = AudioUtilities.GetMicrophone()
        return str(dev.GetId()) if dev else None

    return _call(run, timeout=2.0)


def default_speaker_id() -> str | None:
    """Id of Windows' default playback device (None if unknown)."""

    def run() -> str | None:
        from pycaw.pycaw import AudioUtilities

        dev = AudioUtilities.GetSpeakers()
        return str(dev.id) if dev else None

    return _call(run, timeout=2.0)
