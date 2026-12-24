"""Desktop actions: media and volume keys, brightness, windows, lock/sleep, screen, clipboard, UI.

    media: play_pause | next | previous | stop
    volume: {direction: up|down|mute|set, amount: 10}     amount = percent
    brightness: 60
    window: {action: minimize|maximize|restore|snap_left|snap_right|focus|fullscreen, title: active}
    lock_screen / sleep_computer
    look_at_screen: window | monitor | all                 returns a screenshot for Gemini
    read_clipboard / read_selection / type_text: "..."
    list_ui_elements / click_ui_element: "Save"            Windows UI Automation
"""

from __future__ import annotations

import io
import logging
import subprocess
import time

import guard
import winutil
from actions import Attachment, action

log = logging.getLogger("vira.actions")

SCREENSHOT_MAX_SIDE = 1600  # downscale big screens: plenty for Gemini to read text
MAX_TEXT_CHARS = 8000


def _int(value, default: int = 0) -> int:
    try:
        return int(float(str(value).strip().rstrip("%")))
    except (TypeError, ValueError):
        return default


# --- media & volume ----------------------------------------------------------
@action("media")
def media(command: str = "play_pause") -> str:
    """Media keys: play_pause, next, previous, stop (works with Spotify, YouTube, etc.)."""
    c = command.lower().strip().replace(" ", "_").replace("-", "_")
    alias = {"play": "play_pause", "pause": "play_pause", "resume": "play_pause", "toggle": "play_pause",
             "skip": "next", "next_track": "next", "back": "previous", "prev": "previous"}
    c = alias.get(c, c)
    if c not in ("play_pause", "next", "previous", "stop"):
        raise ValueError(f"unknown media command {command!r}")
    winutil.press(f"media_{c}")
    return f"sent media {c}"


@action("volume")
def volume(direction: str = "up", amount: int | str = 10, app: str = "system") -> str:
    """Change volume silently. direction: up, down, mute (toggle), set. amount: percent.

    app: "system" for the whole computer, or an app name (spotify, chrome, discord...).
    Uses Windows Core Audio (pycaw) so there's no volume pop-up; falls back to media keys.
    """
    import winaudio

    d = direction.lower().strip()
    pct = max(0, min(100, _int(amount, 10)))
    target = (app or "system").lower().strip()
    if target in ("", "system", "all", "master", "computer", "pc", "none", "{app}"):
        target = "system"
    if target != "system" and winaudio.available():
        if d in ("mute", "unmute", "toggle"):
            names = winaudio.toggle_app_mute(target)
            what = "toggled mute for"
        elif d == "set":
            names = winaudio.set_app(target, percent=pct)
            what = f"set to {pct}% for"
        elif d in ("up", "down"):
            names = winaudio.adjust_app(target, pct if d == "up" else -pct)
            what = f"turned {d} {pct}% for"
        else:
            raise ValueError(f"unknown volume direction {direction!r}")
        if not names:
            raise ValueError(f"no app named {app!r} is playing audio right now")
        return f"volume {what} {', '.join(names)}"
    if winaudio.available():
        if d in ("mute", "unmute", "toggle"):
            muted = winaudio.toggle_mute()
            if muted is not None:
                return "muted" if muted else "unmuted"
        elif d in ("set", "up", "down"):
            cur = winaudio.get_master()
            if cur is not None:
                new = {"set": pct, "up": cur + pct, "down": cur - pct}[d]
                new = max(0, min(100, new))
                if winaudio.set_master(new):
                    return f"system volume {cur}% -> {new}%"
    if d in ("mute", "unmute", "toggle"):
        winutil.press("volume_mute")
        return "toggled mute"
    if d == "set":
        winutil.press("volume_down", times=50)  # each key press is 2%
        winutil.press("volume_up", times=round(pct / 2)) if pct else None
        return f"volume set to about {pct}%"
    if d not in ("up", "down"):
        raise ValueError(f"unknown volume direction {direction!r}")
    winutil.press(f"volume_{d}", times=max(1, round(pct / 2)))
    return f"volume {d} by about {pct}%"


@action("brightness")
def brightness(percent: int | str) -> str:
    """Set the built-in display's brightness (laptops; external monitors usually don't support it)."""
    pct = max(0, min(100, _int(percent, 50)))
    cmd = (
        "(Get-CimInstance -Namespace root/WMI -ClassName WmiMonitorBrightnessMethods -ErrorAction Stop)"
        f" | Invoke-CimMethod -MethodName WmiSetBrightness -Arguments @{{Timeout=1; Brightness={pct}}}"
    )
    r = subprocess.run(
        ["powershell", "-NoProfile", "-Command", cmd],
        capture_output=True, text=True, timeout=15, creationflags=subprocess.CREATE_NO_WINDOW,
    )
    if r.returncode != 0:
        raise RuntimeError("this display doesn't support software brightness control")
    return f"brightness set to {pct}%"


# --- windows -----------------------------------------------------------------
@action("window")
def window(action: str = "maximize", title: str = "active") -> str:
    """Manage a window: minimize, maximize, restore, snap_left, snap_right, focus, fullscreen.

    title: part of the window's title or app name (e.g. "chrome"), or "active".
    """
    t = (title or "active").strip()
    hwnd = winutil.foreground()[0] if t.lower() in ("active", "current", "this", "") else winutil.find_window(t)
    if not hwnd:
        raise LookupError(f"no open window matches {title!r}")
    name = winutil.window_title(hwnd) or t
    a = action.lower().strip().replace(" ", "_")
    user32 = winutil.user32
    if a in ("minimize", "minimise", "hide"):
        user32.ShowWindow(hwnd, 6)
    elif a in ("maximize", "maximise"):
        winutil.focus(hwnd)
        user32.ShowWindow(hwnd, 3)
    elif a == "restore":
        user32.ShowWindow(hwnd, 9)
    elif a in ("focus", "show", "switch", "switch_to"):
        winutil.focus(hwnd)
        if not winutil.in_front(hwnd):  # Windows sometimes refuses; don't claim it worked
            now = winutil.foreground()
            raise RuntimeError(f"couldn't bring {name} to the front; {now[1] or now[2] or 'another window'} is still in front")
    elif a in ("snap_left", "snap_right", "left", "right"):
        winutil.focus(hwnd)
        time.sleep(0.15)
        winutil.press("win", "right" if "right" in a else "left")
        time.sleep(0.2)
        winutil.press("esc")  # close the Snap Assist picker
    elif a in ("fullscreen", "full_screen"):
        winutil.focus(hwnd)
        time.sleep(0.15)
        winutil.press("f11")
    else:
        raise ValueError(f"unknown window action {action!r}")
    return f"{a}: {name}"


@action("list_windows")
def list_windows() -> list[dict] | str:
    """List all visible open application windows (title, app, active/minimized state)."""
    return winutil.list_windows() or "no visible application windows"


@action("close_window")
def close_window(title: str = "active") -> str:
    """Politely close a window by title/app name, or 'active' for the front window."""
    t = (title or "active").strip()
    hwnd = winutil.foreground()[0] if t.lower() in ("active", "current", "this", "") else winutil.find_window(t)
    if not hwnd:
        raise LookupError(f"no open window matches {title!r}")
    name = winutil.window_title(hwnd) or t
    winutil.close_window(hwnd)
    if not winutil.window_gone(hwnd):  # a save prompt, say: it's still there
        raise RuntimeError(f"asked {name} to close, but it's still open (it may be waiting on a save prompt or a question)")
    return f"closed {name}"


@action("scroll")
def scroll(direction: str = "down", amount: int | str = 5) -> str:
    """Scroll the active window up, down, left, or right by N wheel notches."""
    n = max(1, min(100, _int(amount, 5)))
    winutil.scroll(direction, n)
    return f"scrolled {direction.lower().strip()} ({n} notches)"


@action("press_hotkey")
def press_hotkey(keys: str) -> str:
    """Press a keyboard shortcut in the front window, e.g. 'ctrl+w', 'ctrl+shift+t', 'ctrl+z'."""
    winutil.press_combo(keys)
    return f"pressed {keys}"


@action("lock_screen")
def lock_screen() -> str:
    """Lock the computer."""
    if not winutil.user32.LockWorkStation():
        raise OSError("could not lock the workstation")
    return "locked"


@action("sleep_computer")
def sleep_computer() -> str:
    """Put the computer to sleep (after a short pause so VIRA can finish talking)."""
    subprocess.Popen(
        ["powershell", "-NoProfile", "-Command",
         "Start-Sleep 4; Add-Type -AssemblyName System.Windows.Forms; "
         "[System.Windows.Forms.Application]::SetSuspendState('Suspend', $false, $false)"],
        creationflags=subprocess.CREATE_NO_WINDOW,
    )
    return "going to sleep in a few seconds"


# --- screen ------------------------------------------------------------------
# Where the last screenshot was taken from (screen pixels), so "click" can map
# a point Gemini sees in the image back onto the screen.
_last_shots: list[tuple[str, tuple[int, int, int, int]]] = []


def _grab(box: tuple[int, int, int, int], label: str, max_side: int = SCREENSHOT_MAX_SIDE) -> Attachment:
    from PIL import ImageGrab

    img = ImageGrab.grab(bbox=box, all_screens=True).convert("RGB")
    img.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=80)
    return Attachment(buf.getvalue(), "image/jpeg", f"screenshot of {label} ({img.width}x{img.height})")


def _layout() -> str:
    mons = winutil.monitors()
    if len(mons) < 2:
        return "one monitor"
    return ", ".join(f"monitor {i} {r[2] - r[0]}x{r[3] - r[1]}" for i, r in enumerate(mons, 1)) + " (left to right)"


@action("look_at_screen")
def look_at_screen(target: str = "monitor") -> list:
    """Screenshot for Gemini to look at.

    target: window (front window), monitor (the screen it's on), a monitor number
    (1 = leftmost), or all (one image per monitor).
    """
    hwnd, title, exe = winutil.foreground()
    t = (target or "monitor").lower().strip().replace("monitor", "").strip() or "monitor"
    mons = winutil.monitors()
    shots: list[tuple[str, tuple[int, int, int, int]]] = []
    if t in ("all", "everything", "screens", "both", "every"):
        shots = [(f"monitor {i}", r) for i, r in enumerate(mons, 1)]
    elif t.isdigit():
        n = int(t)
        if not 1 <= n <= len(mons):
            raise ValueError(f"there is no monitor {n} (found {len(mons)})")
        shots = [(f"monitor {n}", mons[n - 1])]
    elif t in ("window", "app", "active"):
        box = winutil.window_rect(hwnd)
        if box:
            shots = [("the front window", box)]
    if not shots:
        box = winutil.monitor_rect(hwnd) or (mons[0] if mons else None)
        n = winutil.monitor_number(hwnd)
        shots = [(f"monitor {n}" if n else "the screen", box)] if box else []
    if not shots:
        raise RuntimeError("could not find a screen to capture")
    global _last_shots
    _last_shots = shots
    out = [_grab(box, label) for label, box in shots]
    out[0].note += f"; front window: {title!r} ({exe}); layout: {_layout()}"
    if len(out) > 1:
        out[0].note += "; images are in monitor order"
    return out


def _to_screen(x, y, image: int | str = 1) -> tuple[int, int]:
    """Map a 0-1000 point on a recent screenshot to screen pixels."""
    shots = _last_shots
    if not shots:
        hwnd = winutil.foreground()[0]
        box = winutil.monitor_rect(hwnd)
        if not box:
            raise RuntimeError("take a screenshot first (look_at_screen)")
        shots = [("screen", box)]
    i = max(1, min(len(shots), _int(image, 1))) - 1
    left, top, right, bottom = shots[i][1]
    fx = max(0.0, min(1000.0, float(str(x).strip()))) / 1000.0
    fy = max(0.0, min(1000.0, float(str(y).strip()))) / 1000.0
    return left + round(fx * (right - left - 1)), top + round(fy * (bottom - top - 1))


def _name_at(x: int, y: int) -> str:
    """The label of the control at a screen point, or '' if Windows can't tell."""
    try:
        import uiautomation as auto

        with auto.UIAutomationInitializerInThread():
            c = auto.ControlFromPoint(x, y)
            return (c.Name or "").strip() if c else ""
    except Exception:
        return ""


@action("mouse")
def mouse(action: str = "click", x: float | str = 500, y: float | str = 500, image: int | str = 1,
          to_x: float | str = "", to_y: float | str = "") -> str:
    """Move or click the mouse at a point seen in the last screenshot.

    x, y: 0-1000 across / down the screenshot (0,0 = top left). image: which
    screenshot when several were taken (1 = first). action: click, double_click,
    right_click, middle_click, move, or drag (to to_x, to_y).
    """
    a = (action or "click").lower().strip().replace(" ", "_").replace("-", "_")
    px, py = _to_screen(x, y, image)
    if a == "drag":
        if str(to_x).strip() in ("", "none") or str(to_y).strip() in ("", "none"):
            raise ValueError("drag needs to_x and to_y")
        qx, qy = _to_screen(to_x, to_y, image)
        if guard.checking():  # a drag can move or bin files, and the label under it doesn't say so
            guard.block("mouse", {"action": a, "x": str(x), "y": str(y), "image": str(image),
                                  "to_x": str(to_x), "to_y": str(to_y)}, "Drag something on the screen")
            raise guard.NeedsOK("not dragged yet, it needs the user's OK")
        winutil.drag(px, py, qx, qy)
        return f"dragged from ({px}, {py}) to ({qx}, {qy})"
    if a != "move" and guard.checking():
        guard.check_click(_name_at(px, py), "mouse", {"action": a, "x": str(x), "y": str(y), "image": str(image)})
    if not winutil.click_kind(px, py, a):
        raise ValueError(f"unknown mouse action {action!r}")
    time.sleep(0.15)
    return f"{a} at screen ({px}, {py}); now in front: {winutil.foreground()[1]!r}"


@action("move_window")
def move_window(title: str = "active", monitor: int | str = 2, maximize: str = "keep") -> str:
    """Move a window to another monitor (1 = leftmost). maximize: true, false, or keep."""
    t = (title or "active").strip()
    hwnd = winutil.foreground()[0] if t.lower() in ("active", "current", "this", "") else winutil.find_window(t)
    if not hwnd:
        raise LookupError(f"no open window matches {title!r}")
    mons = winutil.monitors()
    m = str(monitor).lower().strip()
    cur = winutil.monitor_number(hwnd)
    if m in ("next", "other"):
        n = cur % len(mons) + 1
    elif m in ("left", "previous"):
        n = max(1, cur - 1)
    elif m == "right":
        n = min(len(mons), cur + 1)
    else:
        n = _int(m, 0)
    mx = str(maximize).lower().strip()
    winutil.move_to_monitor(hwnd, n, True if mx == "true" else False if mx == "false" else None)
    return f"moved {winutil.window_title(hwnd)!r} from monitor {cur} to monitor {n} of {len(mons)}"


@action("read_clipboard")
def read_clipboard() -> str:
    """Return the text on the clipboard."""
    text = winutil.get_clipboard()
    return text[:MAX_TEXT_CHARS] if text else "(the clipboard has no text)"


@action("read_selection")
def read_selection() -> str:
    """Return the text selected in the front window (copies it, then restores the clipboard)."""
    text = winutil.selected_text()
    return text[:MAX_TEXT_CHARS] if text else "(nothing is selected, or the app doesn't allow copying)"


@action("type_text")
def type_text(text: str) -> str:
    """Type text into the front window at the cursor. Line breaks are Shift+Enter (never 'send')."""
    winutil.type_text(str(text))
    return f"typed {len(str(text))} characters into {winutil.foreground()[1]!r}"


@action("set_clipboard")
def set_clipboard(text: str) -> str:
    """Put text on the clipboard."""
    winutil.set_clipboard(str(text))
    return "copied to the clipboard"


# --- UI Automation -----------------------------------------------------------
_CLICKABLE = {
    "ButtonControl", "TabItemControl", "MenuItemControl", "HyperlinkControl", "ListItemControl",
    "CheckBoxControl", "RadioButtonControl", "TreeItemControl", "SplitButtonControl",
}


def _walk(root, max_depth: int = 25, max_nodes: int = 5000):
    """Every control under root, depth first. A branch that throws COM errors is skipped
    instead of ending the whole walk (uiautomation.WalkControl stops at the first one)."""
    stack = [(root, 0)]
    seen = 0
    while stack and seen < max_nodes:
        ctrl, depth = stack.pop()
        if depth:
            seen += 1
            yield ctrl
        if depth >= max_depth:
            continue
        children = []
        try:
            child = ctrl.GetFirstChildControl()
            while child is not None and len(children) < 500:
                children.append(child)
                child = child.GetNextSiblingControl()
        except Exception:
            pass
        stack.extend((c, depth + 1) for c in reversed(children))


def _ui_elements(limit: int = 400) -> list[tuple[str, str, object]]:
    """(type, name, control) for clickable things in the front window.

    Reads each control defensively: modern apps (WinUI Notepad, Chrome) have
    elements that throw COM errors when asked for their properties.
    """
    import uiautomation as auto

    root = auto.ControlFromHandle(winutil.foreground()[0])
    if root is None:
        return []
    found = []
    for ctrl in _walk(root, max_depth=25):
        try:
            kind = ctrl.ControlTypeName
            if kind not in _CLICKABLE:
                continue
            name = (ctrl.Name or "").strip()
            if not name or ctrl.IsOffscreen:
                continue
        except Exception:
            continue
        found.append((kind.removesuffix("Control"), name, ctrl))
        if len(found) >= limit:
            break
    return found


@action("list_ui_elements")
def list_ui_elements() -> str:
    """List the buttons, tabs, links and menu items in the front window."""
    import uiautomation as auto

    with auto.UIAutomationInitializerInThread():  # tools may run on a worker thread
        seen: list[str] = []
        for kind, name, _ctrl in _ui_elements():
            label = f"{kind}: {name[:80]}"
            if label not in seen:
                seen.append(label)
    title = winutil.foreground()[1]
    if not seen:
        return f"No clickable elements found in {title!r}."
    return f"Clickable elements in {title!r}:\n" + "\n".join(seen[:150])


@action("click_ui_element")
def click_ui_element(name: str) -> str:
    """Click a button, tab, link or menu item in the front window by its label."""
    import uiautomation as auto

    with auto.UIAutomationInitializerInThread():  # tools may run on a worker thread
        return _click_ui_element(name)


def _click_ui_element(name: str) -> str:
    needle = name.lower().strip()
    elements = _ui_elements()
    exact = [c for _k, n, c in elements if n.lower() == needle]
    partial = [c for _k, n, c in elements if needle in n.lower()]
    matches = exact or partial
    if not matches:
        raise LookupError(
            f"nothing labelled {name!r} that Windows can click in the front window (some apps don't "
            "expose their buttons). Use the mouse tool instead: click at its position in the screenshot."
        )
    ctrl = matches[0]
    guard.check_click(ctrl.Name or "", "click_ui_element", {"name": name})
    for pattern, method in (("GetInvokePattern", "Invoke"), ("GetSelectionItemPattern", "Select"),
                            ("GetTogglePattern", "Toggle")):
        try:
            p = getattr(ctrl, pattern)()
            if p:
                getattr(p, method)()
                return f"clicked {ctrl.ControlTypeName.removesuffix('Control')} {ctrl.Name!r}"
        except Exception:
            continue
    ctrl.Click(simulateMove=False)
    return f"clicked {ctrl.Name!r}"
