"""Built-in actions: open_url, launch_app, say, wait, current_time, system_status, converse.

An action that returns something (text, a dict...) hands it back to VIRA when
it runs as part of a tool, so VIRA can answer with it.
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import sys
import threading
import time
import webbrowser

from actions import action

log = logging.getLogger("vira.actions")


def _detached_popen(args: list[str]) -> None:
    kw: dict = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
    }
    if sys.platform == "win32":
        kw["creationflags"] = subprocess.CREATE_NO_WINDOW
    subprocess.Popen(args, **kw)


def _find_chrome() -> str | None:
    if sys.platform == "win32":
        for base in (
            os.environ.get("ProgramFiles", r"C:\Program Files"),
            os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"),
            os.environ.get("LOCALAPPDATA", ""),
        ):
            if base:
                p = os.path.join(base, "Google", "Chrome", "Application", "chrome.exe")
                if os.path.isfile(p):
                    return p
    return shutil.which("google-chrome") or shutil.which("chrome")


def _find_cursor() -> str | None:
    local = os.environ.get("LOCALAPPDATA", "")
    if sys.platform == "win32" and local:
        for folder in ("cursor", "Cursor"):
            p = os.path.join(local, "Programs", folder, "Cursor.exe")
            if os.path.isfile(p):
                return p
    return shutil.which("cursor")


# Friendly names for launch_app that need more than a PATH lookup.
APP_FINDERS = {
    "cursor": _find_cursor,
    "chrome": _find_chrome,
}


@action("open_url")
def open_url(url: str, browser: str | None = None, new_window: bool = False) -> str:
    """Open a URL. browser: omit for the system default, or "chrome". Says where it really opened."""
    url = url.strip()
    shown = url if len(url) <= 100 else url[:100] + "..."
    where = "the default browser"
    if browser and browser.lower() == "chrome":
        chrome = _find_chrome()
        if chrome:
            _detached_popen([chrome, *(["--new-window"] if new_window else []), url])
            return f"opened {shown} in Chrome{' in a new window' if new_window else ''}"
        log.warning("Chrome not found; using the default browser for %s", url)
        where = "the default browser, because Chrome wasn't found"
    if sys.platform == "win32":
        # Lets registered apps (e.g. Spotify) handle their own links.
        os.startfile(url)
    else:
        webbrowser.open(url, new=1 if new_window else 0)
    return f"opened {shown} in {where}"


@action("launch_app")
def launch_app(app: str, args: list[str] | None = None) -> None:
    """Start an app by friendly name (cursor, chrome), command on PATH, or full path."""
    finder = APP_FINDERS.get(app.lower())
    exe = finder() if finder else (shutil.which(app) or (app if os.path.isfile(app) else None))
    if exe:
        _detached_popen([exe, *[str(a) for a in (args or [])]])
        return
    if sys.platform == "win32" and not args:
        # Last resort: let Windows resolve it (App Paths entries, URIs like spotify:).
        os.startfile(app)
        return
    raise FileNotFoundError(f"Could not find app {app!r}")


# --- open any installed app by name (Start menu, including Store apps) ----------
_APPS_CACHE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "start_apps.json")
_APPS_MAX_AGE_S = 24 * 3600
_apps_lock = threading.Lock()
_apps: list[dict] | None = None


def _refresh_start_apps() -> list[dict]:
    """Ask Windows for every Start menu app (~5-10 s, so the result is cached on disk)."""
    import json

    global _apps
    r = subprocess.run(
        ["powershell", "-NoProfile", "-NonInteractive", "-Command",
         "[Console]::OutputEncoding=[Text.Encoding]::UTF8; Get-StartApps | Select-Object Name, AppID | ConvertTo-Json -Compress"],
        capture_output=True, text=True, encoding="utf-8", timeout=60, creationflags=subprocess.CREATE_NO_WINDOW,
    )
    items = json.loads(r.stdout or "[]")
    items = [items] if isinstance(items, dict) else items
    apps = [{"name": str(a["Name"]), "id": str(a["AppID"])} for a in items if a.get("Name") and a.get("AppID")]
    if apps:
        os.makedirs(os.path.dirname(_APPS_CACHE), exist_ok=True)
        with open(_APPS_CACHE, "w", encoding="utf-8") as f:
            json.dump(apps, f)
        _apps = apps
    return apps


def _start_apps() -> list[dict]:
    import json

    global _apps
    with _apps_lock:
        if _apps is None and os.path.isfile(_APPS_CACHE):
            try:
                with open(_APPS_CACHE, encoding="utf-8") as f:
                    _apps = json.load(f)
                if time.time() - os.path.getmtime(_APPS_CACHE) > _APPS_MAX_AGE_S:
                    threading.Thread(target=_refresh_start_apps, daemon=True).start()
            except (OSError, ValueError):
                _apps = None
        if _apps is None:
            _refresh_start_apps()
        return _apps or []


def prewarm_start_apps() -> None:
    """Build the app list in the background so the first "open X" is instant."""
    if sys.platform == "win32" and not os.path.isfile(_APPS_CACHE):
        threading.Thread(target=_start_apps, name="start-apps", daemon=True).start()


def _norm(text: str) -> str:
    return " ".join("".join(c if c.isalnum() else " " for c in text.lower()).split())


def _match_app(query: str, apps: list[dict]) -> dict | None:
    q = _norm(query)
    if not q:
        return None
    words = q.split()
    tiers = [
        [a for a in apps if _norm(a["name"]) == q],
        [a for a in apps if _norm(a["name"]).startswith(q)],
        [a for a in apps if f" {q}" in f" {_norm(a['name'])}"],
        [a for a in apps if all(w in _norm(a["name"]) for w in words)],
        # Spoken names split words apart: "anti gravity" -> Antigravity, "one note" -> OneNote.
        [a for a in apps if _norm(a["name"]).replace(" ", "").startswith(q.replace(" ", ""))],
    ]
    for tier in tiers:
        if tier:
            return min(tier, key=lambda a: len(a["name"]))
    return None


APP_WINDOW_TIMEOUT_S = 15.0  # how long to wait for a just-opened app's window


def _place_on_monitor(app_name: str, before: set[int], monitor: int) -> str:
    """Wait for the app's window (a new one, or its existing one) and move it to monitor."""
    import winutil

    deadline = time.monotonic() + APP_WINDOW_TIMEOUT_S
    fallback_at = time.monotonic() + 3.0  # an app that was already open just comes to the front
    while time.monotonic() < deadline:
        found = winutil.app_windows(app_name)
        new = [h for h in found if h not in before]
        pick = new[0] if new else (found[0] if found and time.monotonic() > fallback_at else 0)
        if pick:
            time.sleep(0.4)  # let it finish appearing before moving it
            winutil.move_to_monitor(pick, monitor)
            return f" on monitor {winutil.monitor_number(pick)}"
        time.sleep(0.25)
    return f", but its window didn't appear within {APP_WINDOW_TIMEOUT_S:.0f}s so it wasn't moved"


@action("open_app")
def open_app(name: str, monitor: int | str = "") -> str:
    """Open an installed app by name, e.g. "discord", "notepad", "calculator", "steam", "settings".

    monitor: optionally a monitor number (1 = leftmost) to put its window on.
    """
    import winutil

    query = (name or "").strip()
    mon = str(monitor).strip().lower()
    n = int(mon) if mon.isdigit() else 0
    finder = APP_FINDERS.get(query.lower())
    exe = finder() if finder else None
    label = query
    if exe:
        before = set(winutil.app_windows(query))
        _detached_popen([exe])
    elif sys.platform != "win32":
        launch_app(query)
        return f"opened {query}"
    else:
        app = _match_app(query, _start_apps())
        if app is None and os.path.isfile(_APPS_CACHE):
            app = _match_app(query, _refresh_start_apps())  # maybe installed since the last scan
        if app is not None:
            label = app["name"]
            before = set(winutil.app_windows(label))
            subprocess.Popen(["explorer.exe", "shell:AppsFolder\\" + app["id"]])
        elif shutil.which(query):
            before = set(winutil.app_windows(query))
            _detached_popen([shutil.which(query)])
        else:
            import difflib

            close = difflib.get_close_matches(query, [a["name"] for a in _start_apps()], n=3, cutoff=0.5)
            hint = f" Did you mean: {', '.join(close)}?" if close else ""
            raise FileNotFoundError(f"no installed app called {query!r}.{hint}")
    where = _place_on_monitor(label, before, n) if n else ""
    return f"opened {label}{where}"


@action("say")
def say(text: str, wait: bool = True) -> None:
    """Speak text with Gemini TTS. wait: false moves on while it talks."""
    from tts import speak

    if wait:
        speak(text)
    else:
        threading.Thread(target=speak, args=(text,), daemon=True).start()


@action("wait")
def wait(seconds: float) -> None:
    """Pause before the next step."""
    time.sleep(max(0.0, float(seconds)))


@action("current_time")
def current_time() -> str:
    """Return the local date and time (for VIRA to answer with)."""
    return time.strftime("%A %d %B %Y, %H:%M (%Z)")


@action("system_status")
def system_status(top: int = 5) -> dict:
    """Return CPU, memory, disk, battery, and the busiest processes (for VIRA to answer with)."""
    import psutil

    procs = list(psutil.process_iter(["name"]))
    for p in procs:  # first call primes the per-process CPU counters
        try:
            p.cpu_percent(None)
        except psutil.Error:
            pass
    cpu = psutil.cpu_percent(interval=0.5)
    busiest = []
    for p in procs:
        try:
            busiest.append((p.cpu_percent(None), p.info["name"] or "?"))
        except psutil.Error:
            pass
    busiest.sort(reverse=True)
    mem = psutil.virtual_memory()
    disk = psutil.disk_usage(os.path.abspath(os.sep))
    status: dict = {
        "cpu_percent": cpu,
        "cpu_cores": psutil.cpu_count(),
        "memory_used_percent": mem.percent,
        "memory_used_gb": round(mem.used / 1e9, 1),
        "memory_total_gb": round(mem.total / 1e9, 1),
        "disk_used_percent": disk.percent,
        "disk_free_gb": round(disk.free / 1e9, 1),
        # Per-process CPU is per core, so one process can exceed 100.
        "top_processes_by_cpu": [
            {"name": n, "cpu_percent": round(c, 1)} for c, n in busiest[: max(0, int(top))]
        ],
    }
    battery = psutil.sensors_battery()
    if battery is not None:
        status["battery_percent"] = battery.percent
        status["plugged_in"] = battery.power_plugged
    return status


@action("converse")
def converse(greeting: str | None = None) -> None:
    """Voice chat with the LLM until you go quiet or say goodbye."""
    import conversation

    conversation.converse(greeting)
