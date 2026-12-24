"""Small Windows helpers (ctypes only): the active window, clipboard, key presses, typing.

Everything here is a no-op or returns empty values on other platforms, so
importing it never breaks VIRA.
"""

from __future__ import annotations

import ctypes
import logging
import os
import sys
import time
from ctypes import wintypes

log = logging.getLogger("vira.win")

IS_WINDOWS = sys.platform == "win32"

if IS_WINDOWS:
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

    user32.GetForegroundWindow.restype = wintypes.HWND
    user32.GetWindowTextLengthW.argtypes = [wintypes.HWND]
    user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
    user32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
    user32.MonitorFromWindow.argtypes = [wintypes.HWND, wintypes.DWORD]
    user32.MonitorFromWindow.restype = wintypes.HANDLE
    user32.IsWindowVisible.argtypes = [wintypes.HWND]
    user32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
    user32.SetForegroundWindow.argtypes = [wintypes.HWND]
    user32.IsIconic.argtypes = [wintypes.HWND]
    user32.GetWindow.argtypes = [wintypes.HWND, wintypes.UINT]
    user32.GetWindowLongW.argtypes = [wintypes.HWND, ctypes.c_int]
    user32.PostMessageW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
    user32.OpenClipboard.argtypes = [wintypes.HWND]
    user32.GetClipboardData.argtypes = [wintypes.UINT]
    user32.GetClipboardData.restype = wintypes.HANDLE
    user32.SetClipboardData.argtypes = [wintypes.UINT, wintypes.HANDLE]
    user32.SetClipboardData.restype = wintypes.HANDLE
    kernel32.GlobalLock.argtypes = [wintypes.HGLOBAL]
    kernel32.GlobalLock.restype = wintypes.LPVOID
    kernel32.GlobalUnlock.argtypes = [wintypes.HGLOBAL]
    kernel32.GlobalAlloc.argtypes = [wintypes.UINT, ctypes.c_size_t]
    kernel32.GlobalAlloc.restype = wintypes.HGLOBAL
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.QueryFullProcessImageNameW.argtypes = [
        wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR, ctypes.POINTER(wintypes.DWORD)
    ]

    class MONITORINFO(ctypes.Structure):
        _fields_ = [
            ("cbSize", wintypes.DWORD),
            ("rcMonitor", wintypes.RECT),
            ("rcWork", wintypes.RECT),
            ("dwFlags", wintypes.DWORD),
        ]

    user32.GetMonitorInfoW.argtypes = [wintypes.HANDLE, ctypes.POINTER(MONITORINFO)]
    user32.IsZoomed.argtypes = [wintypes.HWND]
    user32.SetWindowPos.argtypes = [wintypes.HWND, wintypes.HWND, ctypes.c_int, ctypes.c_int,
                                    ctypes.c_int, ctypes.c_int, wintypes.UINT]
    user32.MonitorFromPoint.argtypes = [wintypes.POINT, wintypes.DWORD]
    user32.MonitorFromPoint.restype = wintypes.HANDLE

# Virtual-key codes used by the system/media/hotkey actions.
VK = {
    "ctrl": 0x11, "control": 0x11, "shift": 0x10, "alt": 0x12, "win": 0x5B, "windows": 0x5B,
    "enter": 0x0D, "return": 0x0D, "tab": 0x09, "esc": 0x1B, "escape": 0x1B, "space": 0x20,
    "backspace": 0x08, "bs": 0x08, "delete": 0x2E, "del": 0x2E, "insert": 0x2D, "ins": 0x2D,
    "home": 0x24, "end": 0x23, "pageup": 0x21, "pgup": 0x21, "pagedown": 0x22, "pgdn": 0x22,
    "left": 0x25, "up": 0x26, "right": 0x27, "down": 0x28, "printscreen": 0x2C,
    "plus": 0xBB, "=": 0xBB, "minus": 0xBD, "-": 0xBD, "comma": 0xBC, ",": 0xBC,
    "period": 0xBE, ".": 0xBE, "slash": 0xBF, "/": 0xBF,
    "volume_mute": 0xAD, "volume_down": 0xAE, "volume_up": 0xAF,
    "media_next": 0xB0, "media_previous": 0xB1, "media_stop": 0xB2, "media_play_pause": 0xB3,
    **{str(n): 0x30 + n for n in range(10)},
    **{f"f{i}": 0x6F + i for i in range(1, 25)},
}
# Map lowercase letters to uppercase ASCII virtual-key codes (0x41-0x5A).
for _ch in "abcdefghijklmnopqrstuvwxyz":
    VK[_ch] = ord(_ch.upper())

_KEYEVENTF_KEYUP = 0x0002
_EXTENDED = {
    0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0x27, 0x28, 0x2D, 0x2E, 0x5B,
    0xAD, 0xAE, 0xAF, 0xB0, 0xB1, 0xB2, 0xB3,
}
_MOUSEEVENTF_WHEEL = 0x0800
_MOUSEEVENTF_HWHEEL = 0x01000
_WHEEL_DELTA = 120
_WM_CLOSE = 0x0010


# --- windows -----------------------------------------------------------------
def window_title(hwnd) -> str:
    if not IS_WINDOWS or not hwnd:
        return ""
    n = user32.GetWindowTextLengthW(hwnd)
    buf = ctypes.create_unicode_buffer(n + 1)
    user32.GetWindowTextW(hwnd, buf, n + 1)
    return buf.value


def window_exe(hwnd) -> str:
    """Executable file name of the process that owns a window, e.g. 'chrome.exe'."""
    if not IS_WINDOWS or not hwnd:
        return ""
    pid = wintypes.DWORD()
    user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
    handle = kernel32.OpenProcess(0x1000, False, pid.value)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        return ""
    try:
        size = wintypes.DWORD(1024)
        buf = ctypes.create_unicode_buffer(size.value)
        if kernel32.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(size)):
            return os.path.basename(buf.value)
        return ""
    finally:
        kernel32.CloseHandle(handle)


def foreground() -> tuple[int, str, str]:
    """(hwnd, title, exe) of the window in front."""
    if not IS_WINDOWS:
        return 0, "", ""
    hwnd = user32.GetForegroundWindow()
    return int(hwnd or 0), window_title(hwnd), window_exe(hwnd)


def _is_app_window(hwnd) -> bool:
    """A normal top-level window you'd see in Alt+Tab (not a popup host, tool or hidden UWP frame)."""
    if not user32.IsWindowVisible(hwnd) or user32.GetWindow(hwnd, 4):  # GW_OWNER
        return False
    if user32.GetWindowLongW(hwnd, -20) & 0x00000080:  # WS_EX_TOOLWINDOW
        return False
    cloaked = wintypes.DWORD()
    try:  # suspended Store apps keep an invisible ("cloaked") window around
        if ctypes.windll.dwmapi.DwmGetWindowAttribute(
            wintypes.HWND(hwnd), 14, ctypes.byref(cloaked), ctypes.sizeof(cloaked)
        ) == 0 and cloaked.value:
            return False
    except OSError:
        pass
    r = window_rect(int(hwnd))
    return bool(r and r[2] - r[0] > 1 and r[3] - r[1] > 1 and window_title(hwnd).strip())


def app_windows(name: str) -> list[int]:
    """App windows matching name, best match first (front-most first within a rank).

    Rank: the app's own program ("claude" -> claude.exe), then window titles
    containing the name ("claude" -> a Chrome tab titled Claude), then programs
    whose name contains it. Spaces are ignored ("anti gravity" finds Antigravity).
    """
    if not IS_WINDOWS:
        return []
    needle = "".join(name.lower().split()).removesuffix(".exe")
    if not needle:
        return []
    ranks: tuple[list[int], list[int], list[int]] = ([], [], [])

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def cb(hwnd, _lp):
        if _is_app_window(hwnd):
            exe = window_exe(hwnd).lower().removesuffix(".exe")
            title = "".join(window_title(hwnd).lower().split())
            if exe == needle:
                ranks[0].append(int(hwnd))
            elif needle in title:
                ranks[1].append(int(hwnd))
            elif needle in exe:
                ranks[2].append(int(hwnd))
        return True

    user32.EnumWindows(cb, 0)  # z-order: front-most first
    return ranks[0] + ranks[1] + ranks[2]


def find_window(title_part: str) -> int:
    """The best-matching app window for a name or title (see app_windows), or 0."""
    found = app_windows(title_part)
    return found[0] if found else 0


def list_windows() -> list[dict]:
    """All visible top-level application windows (excluding tool/overlay windows)."""
    if not IS_WINDOWS:
        return []
    fg = int(user32.GetForegroundWindow() or 0)
    items: list[dict] = []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def cb(hwnd, _lp):
        if not _is_app_window(hwnd):
            return True
        title = window_title(hwnd).strip()
        h = int(hwnd)
        items.append({
            "title": title[:120],
            "app": window_exe(hwnd),
            "monitor": monitor_number(h),
            "active": h == fg,
            "minimized": bool(user32.IsIconic(hwnd)),
        })
        return True

    user32.EnumWindows(cb, 0)
    return items


def close_window(hwnd: int) -> None:
    """Politely ask a window to close (WM_CLOSE)."""
    if not IS_WINDOWS or not hwnd:
        return
    user32.PostMessageW(hwnd, _WM_CLOSE, 0, 0)


def window_gone(hwnd: int, timeout: float = 1.5) -> bool:
    """True once a window has closed or hidden itself (waits up to timeout seconds for it)."""
    if not IS_WINDOWS or not hwnd:
        return True
    end = time.monotonic() + timeout
    while True:
        if not user32.IsWindow(hwnd) or not user32.IsWindowVisible(hwnd):
            return True
        if time.monotonic() >= end:
            return False
        time.sleep(0.05)


def in_front(hwnd: int, timeout: float = 0.6) -> bool:
    """True if hwnd (or a window it owns, like a dialog) is in front, waiting up to timeout seconds."""
    if not IS_WINDOWS or not hwnd:
        return False
    end = time.monotonic() + timeout
    while True:
        fg = int(user32.GetForegroundWindow() or 0)
        if fg == hwnd or int(ctypes.windll.user32.GetAncestor(fg, 3) or 0) == hwnd:  # GA_ROOTOWNER
            return True
        if time.monotonic() >= end:
            return False
        time.sleep(0.05)


def focus(hwnd: int) -> None:
    if not IS_WINDOWS or not hwnd:
        return
    if user32.IsIconic(hwnd):
        user32.ShowWindow(hwnd, 9)  # SW_RESTORE
    # Windows only lets the foreground process hand focus over; a tap of Alt unlocks it.
    press("alt")
    user32.SetForegroundWindow(hwnd)


def window_rect(hwnd: int) -> tuple[int, int, int, int] | None:
    if not IS_WINDOWS or not hwnd:
        return None
    r = wintypes.RECT()
    if not user32.GetWindowRect(hwnd, ctypes.byref(r)):
        return None
    return r.left, r.top, r.right, r.bottom


def monitor_rect(hwnd: int) -> tuple[int, int, int, int] | None:
    """Bounds of the monitor showing hwnd (the primary one if hwnd is 0)."""
    if not IS_WINDOWS:
        return None
    mon = user32.MonitorFromWindow(hwnd or None, 1)  # MONITOR_DEFAULTTOPRIMARY
    info = MONITORINFO()
    info.cbSize = ctypes.sizeof(MONITORINFO)
    if not user32.GetMonitorInfoW(mon, ctypes.byref(info)):
        return None
    r = info.rcMonitor
    return r.left, r.top, r.right, r.bottom


# --- keyboard ----------------------------------------------------------------
def _key(vk: int, up: bool) -> None:
    flags = (_KEYEVENTF_KEYUP if up else 0) | (0x0001 if vk in _EXTENDED else 0)
    user32.keybd_event(vk, 0, flags, 0)


def press(*keys: str, times: int = 1) -> None:
    """Press a key or a combination, e.g. press('ctrl', 'c'), press('volume_up', times=5)."""
    if not IS_WINDOWS:
        raise OSError("Key presses are only supported on Windows")
    codes = []
    for k in keys:
        kl = k.lower().strip()
        if kl not in VK:
            raise ValueError(f"unknown key {k!r}")
        codes.append(VK[kl])
    for _ in range(max(1, times)):
        for c in codes:
            _key(c, False)
        for c in reversed(codes):
            _key(c, True)
        if times > 1:
            time.sleep(0.01)


def press_combo(combo: str) -> None:
    """Parse and press a shortcut string like 'ctrl+w', 'ctrl+shift+t', or 'alt+tab'."""
    parts = [p.strip().lower() for p in combo.replace(" ", "+").split("+") if p.strip()]
    if not parts:
        raise ValueError("empty shortcut")
    press(*parts)


def scroll(direction: str = "down", amount: int = 5) -> None:
    """Scroll the mouse wheel at the current cursor position (up, down, left, right)."""
    if not IS_WINDOWS:
        raise OSError("Scrolling is only supported on Windows")
    d = direction.lower().strip()
    steps = max(1, min(100, int(amount)))
    if d in ("up", "down"):
        flag = _MOUSEEVENTF_WHEEL
        sign = 1 if d == "up" else -1
    elif d in ("left", "right"):
        flag = _MOUSEEVENTF_HWHEEL
        sign = 1 if d == "right" else -1
    else:
        raise ValueError(f"unknown scroll direction {direction!r} (use up, down, left, right)")
    # The wheel scrolls whatever is under the mouse: if that isn't the front
    # window (e.g. the mouse is on the other monitor), park it over the window first.
    hwnd = foreground()[0]
    r = window_rect(hwnd)
    if r:
        cx, cy = cursor_pos()
        if not (r[0] <= cx < r[2] and r[1] <= cy < r[3]):
            move_mouse((r[0] + r[2]) // 2, (r[1] + r[3]) // 2)
    # Send in smooth notches so browsers/apps don't drop huge single deltas.
    delta = ctypes.c_int32(sign * _WHEEL_DELTA).value
    for _ in range(steps):
        user32.mouse_event(flag, 0, 0, delta, 0)
        if steps > 1:
            time.sleep(0.015)


class _KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class _INPUT(ctypes.Structure):
    class _U(ctypes.Union):
        _fields_ = [("ki", _KEYBDINPUT), ("_pad", ctypes.c_byte * 32)]

    _anonymous_ = ("u",)
    _fields_ = [("type", wintypes.DWORD), ("u", _U)]


def type_text(text: str) -> None:
    """Type text into the focused window. Newlines become Shift+Enter (a line break, not 'send')."""
    if not IS_WINDOWS:
        raise OSError("Typing is only supported on Windows")
    for line_no, line in enumerate(text.replace("\r\n", "\n").split("\n")):
        if line_no:
            press("shift", "enter")
        inputs = []
        for ch in line:
            for unit in _utf16_units(ch):
                for up in (False, True):
                    inp = _INPUT(type=1)  # INPUT_KEYBOARD
                    inp.ki = _KEYBDINPUT(0, unit, 0x0004 | (_KEYEVENTF_KEYUP if up else 0), 0, 0)
                    inputs.append(inp)
        if inputs:
            arr = (_INPUT * len(inputs))(*inputs)
            user32.SendInput(len(inputs), arr, ctypes.sizeof(_INPUT))


def _utf16_units(ch: str) -> list[int]:
    data = ch.encode("utf-16-le")
    return [int.from_bytes(data[i : i + 2], "little") for i in range(0, len(data), 2)]


# --- clipboard ---------------------------------------------------------------
_CF_UNICODETEXT = 13


def _open_clipboard() -> bool:
    for _ in range(10):  # another app may hold it for a moment
        if user32.OpenClipboard(None):
            return True
        time.sleep(0.03)
    return False


def get_clipboard() -> str:
    if not IS_WINDOWS or not _open_clipboard():
        return ""
    try:
        handle = user32.GetClipboardData(_CF_UNICODETEXT)
        if not handle:
            return ""
        ptr = kernel32.GlobalLock(handle)
        try:
            return ctypes.wstring_at(ptr) if ptr else ""
        finally:
            kernel32.GlobalUnlock(handle)
    finally:
        user32.CloseClipboard()


def set_clipboard(text: str) -> None:
    if not IS_WINDOWS or not _open_clipboard():
        return
    try:
        user32.EmptyClipboard()
        data = (text + "\0").encode("utf-16-le")
        handle = kernel32.GlobalAlloc(0x0002, len(data))  # GMEM_MOVEABLE
        ptr = kernel32.GlobalLock(handle)
        ctypes.memmove(ptr, data, len(data))
        kernel32.GlobalUnlock(handle)
        user32.SetClipboardData(_CF_UNICODETEXT, handle)
    finally:
        user32.CloseClipboard()


def selected_text() -> str:
    """Copy whatever is selected in the front window (Ctrl+C), then put the old clipboard back."""
    before = get_clipboard()
    set_clipboard("")
    press("ctrl", "c")
    text = ""
    for _ in range(15):
        time.sleep(0.04)
        text = get_clipboard()
        if text:
            break
    set_clipboard(before)
    return text


# --- DPI, monitors, mouse ------------------------------------------------------
def make_dpi_aware() -> None:
    """Use real pixels everywhere.

    Without this, on a screen scaled to 200% Windows reports window and monitor
    coordinates at half size while screenshots are taken in real pixels, so
    "look at my screen" captured only the top-left quarter. Call before any
    window is created; safe to call more than once.
    """
    if not IS_WINDOWS:
        return
    try:
        user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))  # PER_MONITOR_AWARE_V2
    except Exception:
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except Exception:
            user32.SetProcessDPIAware()


if IS_WINDOWS:
    make_dpi_aware()


def monitors() -> list[tuple[int, int, int, int]]:
    """(left, top, right, bottom) of each monitor, numbered 1, 2... from left to right."""
    if not IS_WINDOWS:
        return []
    rects: list[tuple[int, int, int, int]] = []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HMONITOR, wintypes.HDC, ctypes.POINTER(wintypes.RECT), wintypes.LPARAM)
    def cb(_hm, _hdc, rect, _lp):
        r = rect.contents
        rects.append((r.left, r.top, r.right, r.bottom))
        return True

    user32.EnumDisplayMonitors(None, None, cb, 0)
    return sorted(rects, key=lambda r: (r[0], r[1]))


def _monitor_info(hmon) -> tuple[tuple[int, int, int, int], tuple[int, int, int, int]] | None:
    info = MONITORINFO()
    info.cbSize = ctypes.sizeof(MONITORINFO)
    if not user32.GetMonitorInfoW(hmon, ctypes.byref(info)):
        return None
    m, w = info.rcMonitor, info.rcWork
    return (m.left, m.top, m.right, m.bottom), (w.left, w.top, w.right, w.bottom)


def monitor_number(hwnd: int) -> int:
    """Which monitor (1 = leftmost) a window is mostly on; 0 if unknown."""
    rect = monitor_rect(hwnd)
    mons = monitors()
    return mons.index(rect) + 1 if rect in mons else 0


def work_area(n: int) -> tuple[int, int, int, int]:
    """Monitor n's usable area (without the taskbar)."""
    mons = monitors()
    if not 1 <= n <= len(mons):
        raise ValueError(f"there is no monitor {n} (found {len(mons)})")
    left, top, right, bottom = mons[n - 1]
    pt = wintypes.POINT((left + right) // 2, (top + bottom) // 2)
    info = _monitor_info(user32.MonitorFromPoint(pt, 2))
    return info[1] if info else mons[n - 1]


def move_to_monitor(hwnd: int, n: int, maximize: bool | None = None) -> None:
    """Move a window to monitor n, keeping its relative position and size.

    maximize: True/False to force it; None keeps the window's current state.
    """
    if not IS_WINDOWS or not hwnd:
        return
    was_max = bool(user32.IsZoomed(hwnd))
    src = monitor_rect(hwnd)
    dst = work_area(n)
    user32.ShowWindow(hwnd, 9)  # SW_RESTORE: a maximized window can't be moved
    r = window_rect(hwnd) or dst
    w, h = r[2] - r[0], r[3] - r[1]
    dw, dh = dst[2] - dst[0], dst[3] - dst[1]
    w, h = min(w, dw), min(h, dh)
    if src:
        # Same relative spot on the new screen.
        fx = (r[0] - src[0]) / max(1, (src[2] - src[0]) - w)
        fy = (r[1] - src[1]) / max(1, (src[3] - src[1]) - h)
        x = dst[0] + int(max(0.0, min(1.0, fx)) * max(0, dw - w))
        y = dst[1] + int(max(0.0, min(1.0, fy)) * max(0, dh - h))
    else:
        x, y = dst[0] + (dw - w) // 2, dst[1] + (dh - h) // 2
    user32.SetWindowPos(hwnd, 0, x, y, w, h, 0x0004 | 0x0040)  # SWP_NOZORDER | SWP_SHOWWINDOW
    if maximize or (maximize is None and was_max):
        user32.ShowWindow(hwnd, 3)  # SW_SHOWMAXIMIZED on the new monitor
    focus(hwnd)


_MOUSE_FLAGS = {
    "left": (0x0002, 0x0004),  # LEFTDOWN, LEFTUP
    "right": (0x0008, 0x0010),
    "middle": (0x0020, 0x0040),
}


def cursor_pos() -> tuple[int, int]:
    p = wintypes.POINT()
    user32.GetCursorPos(ctypes.byref(p))
    return p.x, p.y


def move_mouse(x: int, y: int) -> None:
    if not IS_WINDOWS:
        raise OSError("Mouse control is only supported on Windows")
    user32.SetCursorPos(int(x), int(y))


def click(x: int | None = None, y: int | None = None, button: str = "left", count: int = 1) -> None:
    """Click at (x, y) in screen pixels, or where the cursor is."""
    if not IS_WINDOWS:
        raise OSError("Mouse control is only supported on Windows")
    down, up = _MOUSE_FLAGS[button]
    if x is None or y is None:
        for i in range(max(1, count)):
            user32.mouse_event(down, 0, 0, 0, 0)
            user32.mouse_event(up, 0, 0, 0, 0)
            if i + 1 < count:
                time.sleep(0.06)
        return
    # Each button event carries the position itself (absolute, virtual desktop), so the
    # click lands at (x, y) even if the user's hand moves the cursor at the same moment.
    move_mouse(x, y)
    time.sleep(0.03)
    vx, vy = user32.GetSystemMetrics(76), user32.GetSystemMetrics(77)  # SM_X/YVIRTUALSCREEN
    vw, vh = user32.GetSystemMetrics(78), user32.GetSystemMetrics(79)
    ax = round((int(x) - vx) * 65535 / max(1, vw - 1))
    ay = round((int(y) - vy) * 65535 / max(1, vh - 1))
    flags = 0x0001 | 0x8000 | 0x4000  # MOVE | ABSOLUTE | VIRTUALDESK
    for i in range(max(1, count)):
        user32.mouse_event(flags | down, ax, ay, 0, 0)
        user32.mouse_event(flags | up, ax, ay, 0, 0)
        if i + 1 < count:
            time.sleep(0.06)


_CLICK_KINDS = {
    **dict.fromkeys(("move", "hover", "point"), ("move", 1)),
    **dict.fromkeys(("click", "left_click", "single_click"), ("left", 1)),
    **dict.fromkeys(("double_click", "doubleclick", "double"), ("left", 2)),
    **dict.fromkeys(("right_click", "rightclick", "right", "context"), ("right", 1)),
    **dict.fromkeys(("middle_click", "middle"), ("middle", 1)),
}


def click_kind(x: int, y: int, kind: str) -> bool:
    """Click (or move, double/right/middle click) at (x, y) by name. False if the name is unknown."""
    k = (kind or "click").lower().strip().replace(" ", "_").replace("-", "_")
    if k not in _CLICK_KINDS:
        return False
    button, count = _CLICK_KINDS[k]
    if button == "move":
        move_mouse(x, y)
    else:
        click(x, y, button=button, count=count)
    return True


def drag(x1: int, y1: int, x2: int, y2: int) -> None:
    if not IS_WINDOWS:
        raise OSError("Mouse control is only supported on Windows")
    move_mouse(x1, y1)
    time.sleep(0.05)
    user32.mouse_event(0x0002, 0, 0, 0, 0)
    steps = 12
    for i in range(1, steps + 1):
        move_mouse(x1 + (x2 - x1) * i // steps, y1 + (y2 - y1) * i // steps)
        time.sleep(0.015)
    user32.mouse_event(0x0004, 0, 0, 0, 0)
