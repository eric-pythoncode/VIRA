"""open_url_on_monitor: open a URL in a new Chrome window on a chosen monitor.

Chrome often ignores --window-position when it is already running, so after
launching we wait for the new window to appear and move it ourselves
(SetWindowPos), then maximize it or make it fullscreen. Windows only.

Monitors are numbered 1, 2, 3... from left to right.
"""

from __future__ import annotations

import ctypes
import logging
import os
import subprocess
import time
from ctypes import wintypes

from actions import action
from actions.builtin import _find_chrome  # reuse the existing Chrome finder

log = logging.getLogger("vira.actions")

NEW_WINDOW_TIMEOUT_S = 8.0  # how long to wait for Chrome's new window to show up

user32 = ctypes.windll.user32
kernel32 = ctypes.windll.kernel32


def _monitors() -> list[tuple[int, int, int, int]]:
    """(left, top, right, bottom) per monitor, sorted left to right."""
    rects = []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HMONITOR, wintypes.HDC,
                        ctypes.POINTER(wintypes.RECT), wintypes.LPARAM)
    def cb(_hm, _hdc, rect, _lp):
        r = rect.contents
        rects.append((r.left, r.top, r.right, r.bottom))
        return True

    user32.EnumDisplayMonitors(None, None, cb, 0)
    return sorted(rects)


def _exe_name(hwnd: int) -> str:
    """File name of the process that owns a window, lowercased ('' if unknown)."""
    pid = wintypes.DWORD()
    user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
    hproc = kernel32.OpenProcess(0x1000, False, pid.value)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not hproc:
        return ""
    try:
        buf = ctypes.create_unicode_buffer(4096)
        size = wintypes.DWORD(len(buf))
        if not kernel32.QueryFullProcessImageNameW(hproc, 0, buf, ctypes.byref(size)):
            return ""
        return os.path.basename(buf.value).lower()
    finally:
        kernel32.CloseHandle(hproc)


def _chrome_windows() -> set[int]:
    """Handles of Chrome's top-level browser windows (not popups or tool windows)."""
    found: set[int] = set()

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def cb(hwnd, _lp):
        if user32.GetWindow(hwnd, 4):  # GW_OWNER: owned windows are dialogs/popups
            return True
        if user32.GetWindowLongW(hwnd, -20) & 0x80:  # GWL_EXSTYLE & WS_EX_TOOLWINDOW
            return True
        if not user32.IsWindowVisible(hwnd) and not user32.IsIconic(hwnd):
            return True
        r = wintypes.RECT()
        if not user32.GetWindowRect(hwnd, ctypes.byref(r)):
            return True
        if r.right - r.left < 80 or r.bottom - r.top < 80:
            return True
        if _exe_name(hwnd) == "chrome.exe":
            found.add(int(hwnd))
        return True

    user32.EnumWindows(cb, 0)
    return found


def _wait_for_new_window(before: set[int]) -> int | None:
    """The largest Chrome window that wasn't there before, or None on timeout."""
    deadline = time.monotonic() + NEW_WINDOW_TIMEOUT_S
    while time.monotonic() < deadline:
        time.sleep(0.12)
        new = _chrome_windows() - before
        if new:
            def area(h: int) -> int:
                r = wintypes.RECT()
                user32.GetWindowRect(h, ctypes.byref(r))
                return max(0, r.right - r.left) * max(0, r.bottom - r.top)

            return max(new, key=area)
    return None


def _snap(hwnd: int, rect: tuple[int, int, int, int], fullscreen: bool) -> None:
    """Move a window onto a monitor, then maximize it (or press F11 for fullscreen)."""
    left, top, right, bottom = rect
    user32.ShowWindow(hwnd, 9)  # SW_RESTORE: a maximized window can't be moved
    # SWP_SHOWWINDOW | SWP_FRAMECHANGED
    user32.SetWindowPos(hwnd, 0, left, top, right - left, bottom - top, 0x0040 | 0x0020)
    user32.ShowWindow(hwnd, 3)  # SW_SHOWMAXIMIZED: maximizes on the monitor it's now on
    if not fullscreen:
        return
    # F11 goes to the focused window, so bring this one to the front first.
    fg = user32.GetForegroundWindow()
    tid_target = user32.GetWindowThreadProcessId(hwnd, None)
    tid_fg = user32.GetWindowThreadProcessId(fg, None) if fg else 0
    if tid_fg and tid_target:
        user32.AttachThreadInput(tid_fg, tid_target, True)
    user32.SetForegroundWindow(hwnd)
    if tid_fg and tid_target:
        user32.AttachThreadInput(tid_fg, tid_target, False)
    user32.keybd_event(0x7A, 0, 0, 0)  # VK_F11 down
    user32.keybd_event(0x7A, 0, 0x0002, 0)  # VK_F11 up


@action("open_url_on_monitor")
def open_url_on_monitor(url: str, monitor: int = 1, fullscreen: bool = False) -> None:
    """Open a URL in a new Chrome window on monitor N (1 = leftmost)."""
    chrome = _find_chrome()
    if not chrome:
        raise FileNotFoundError("Chrome not found")
    mons = _monitors()
    if not mons:
        raise RuntimeError("No monitors detected")
    n = int(monitor)
    if not 1 <= n <= len(mons):
        log.warning("Monitor %d requested but only %d found; using the nearest one.", n, len(mons))
        n = max(1, min(n, len(mons)))
    rect = mons[n - 1]
    full = str(fullscreen).strip().lower() == "true"

    before = _chrome_windows()
    subprocess.Popen(
        [chrome, "--new-window", f"--window-position={rect[0]},{rect[1]}", url.strip()],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )
    hwnd = _wait_for_new_window(before)
    if hwnd is None:
        log.warning("Chrome's new window didn't appear within %.0fs; left it where it opened.",
                    NEW_WINDOW_TIMEOUT_S)
        return
    _snap(hwnd, rect, full)
    log.info("Opened %s on monitor %d%s.", url.strip(), n, " (fullscreen)" if full else "")
