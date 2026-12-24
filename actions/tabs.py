"""Real browser tab control: switch by title or number, next/previous, close, new, reopen, list.

Tabs are read from the browser's own tab strip with Windows UI Automation, so
"switch to the work email tab" picks the tab whose title says that, instead
of the model guessing a Ctrl+number shortcut.
"""

from __future__ import annotations

import difflib
import logging
import re
import time

import winutil
from actions import action

log = logging.getLogger("vira.tabs")

BROWSERS = ("chrome", "msedge", "brave", "firefox", "opera", "vivaldi", "arc")
_NUMBERS = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
    "sixteen seventeen eighteen nineteen twenty".split())}
_ORDINALS = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7,
             "eighth": 8, "ninth": 9, "tenth": 10}
_FILLER = {"the", "a", "an", "tab", "tabs", "my", "to", "on", "in", "page", "website", "site", "one", "that"}


def _is_browser(hwnd: int) -> bool:
    exe = (winutil.window_exe(hwnd) or "").lower().removesuffix(".exe")
    return exe in BROWSERS


def _browser_window() -> int:
    """The front window if it's a browser, else the most recently used browser window."""
    hwnd = winutil.foreground()[0]
    if hwnd and _is_browser(hwnd):
        return hwnd
    for name in BROWSERS:
        for h in winutil.app_windows(name):  # front-most first
            if _is_browser(h):
                return h
    raise LookupError("no browser window is open")


def _tabs(hwnd: int) -> list[tuple[str, object]]:
    """(title, control) for each tab in the window's tab strip, left to right."""
    import uiautomation as auto

    from actions.system import _walk

    root = auto.ControlFromHandle(hwnd)
    tabs = []
    for ctrl in _walk(root, max_depth=18, max_nodes=4000):
        try:
            if ctrl.ControlTypeName != "TabItemControl":
                continue
            name = (ctrl.Name or "").strip()
        except Exception:
            continue
        # Hover cards add "- Memory usage - 19.9 MB" (Edge/Chrome) to the tab's name.
        name = re.sub(r"\s*-\s*(Memory usage|High memory usage)\b.*$", "", name, flags=re.I).strip()
        if name:
            tabs.append((name, ctrl))
    return tabs


def _number(target: str) -> int | None:
    t = target.lower().strip().removeprefix("tab").strip().removeprefix("number").strip()
    if t.isdigit():
        return int(t)
    if t in ("last", "final", "end"):
        return -1
    return _NUMBERS.get(t) or _ORDINALS.get(t)


def _best_match(target: str, titles: list[str]) -> int | None:
    """Index of the tab whose title best matches the spoken words, or None."""
    words = [w for w in re.findall(r"[a-z0-9]+", target.lower()) if w not in _FILLER]
    if not words:
        return None
    best, best_score = None, 0.0
    for i, title in enumerate(titles):
        t = title.lower()
        t_words = re.findall(r"[a-z0-9]+", t)
        hits = 0.0
        for w in words:
            if w in t_words:
                hits += 1
            elif w in t or any(difflib.SequenceMatcher(None, w, tw).ratio() >= 0.8 for tw in t_words):
                hits += 0.8  # "scool" ~ "school", "gmail" in "gmail.com"
        score = hits / len(words)
        if score > best_score:
            best, best_score = i, score
    return best if best_score >= 0.5 else None


def _selected(ctrl) -> bool:
    try:
        p = ctrl.GetSelectionItemPattern()
        return bool(p and p.IsSelected)
    except Exception:
        return False


def _select(ctrl) -> None:
    """Select a tab through UI Automation (no keys, no focus needed); click it if that didn't take."""
    for pattern, method in (("GetSelectionItemPattern", "Select"), ("GetInvokePattern", "Invoke")):
        try:
            p = getattr(ctrl, pattern)()
            if p:
                getattr(p, method)()
                break
        except Exception:
            continue
    for _ in range(10):
        if _selected(ctrl):
            return
        time.sleep(0.05)
    ctrl.Click(simulateMove=False)


def _front(hwnd: int, for_keys: bool = True) -> None:
    """Bring the browser to the front. For keyboard shortcuts it must really be there,
    or the keys would land in whatever app you're using, so then refuse instead."""
    if winutil.foreground()[0] != hwnd:
        winutil.focus(hwnd)
        time.sleep(0.2)
    if for_keys and winutil.foreground()[0] != hwnd:
        raise RuntimeError("couldn't bring the browser to the front, so no keys were pressed")


def _note(text: str) -> None:
    try:
        import hud

        hud.action(text)
    except Exception:
        pass


@action("browser_tab")
def browser_tab(action: str = "switch", target: str = "") -> str | list[str] | None:
    """Switch/close a tab by title words or number, or next, previous, new, reopen, list."""
    import uiautomation as auto

    a = (action or "switch").lower().strip().replace(" ", "_")
    target = (target or "").strip()
    hwnd = _browser_window()
    keys = {"next": "ctrl+tab", "previous": "ctrl+shift+tab", "prev": "ctrl+shift+tab", "back": "ctrl+shift+tab",
            "new": "ctrl+t", "open": "ctrl+t", "reopen": "ctrl+shift+t", "restore": "ctrl+shift+t"}
    if a in keys:
        _front(hwnd)
        winutil.press_combo(keys[a])
        did = {"ctrl+t": "a new tab", "ctrl+tab": "the next tab", "ctrl+shift+tab": "the previous tab",
               "ctrl+shift+t": "the last closed tab"}[keys[a]]
        return f"pressed {keys[a]} for {did} in '{winutil.window_title(hwnd)}' (keys can't be checked: look if it matters)"
    if a in ("close", "close_tab") and not target:
        _front(hwnd)
        winutil.press_combo("ctrl+w")
        return f"pressed ctrl+w to close the current tab in '{winutil.window_title(hwnd)}'"
    with auto.UIAutomationInitializerInThread():  # tools run on a worker thread
        tabs = _tabs(hwnd)
        titles = [t for t, _ in tabs]
        if a in ("list", "show", "which"):
            return [f"{i}. {t}" for i, t in enumerate(titles, 1)] or "no tabs found in that window"
        if a not in ("switch", "go", "select", "focus", "close", "close_tab"):
            raise ValueError(f"unknown tab action {action!r}: use switch, next, previous, close, new, reopen or list")
        if not target:
            raise ValueError("which tab? give words from its title or its number")
        if not tabs:
            raise LookupError("couldn't read this browser's tabs")
        n = _number(target)
        if n is not None:
            if n == -1:
                n = len(tabs)
            if not 1 <= n <= len(tabs):
                raise LookupError(f"there are only {len(tabs)} tabs")
            i = n - 1
        else:
            i = _best_match(target, titles)
            if i is None:
                listing = "; ".join(f"{k}. {t[:60]}" for k, t in enumerate(titles, 1))
                raise LookupError(f"no tab matches {target!r}. Open tabs: {listing}")
        _front(hwnd, for_keys=a.startswith("close"))
        _select(tabs[i][1])
    title = titles[i]
    if a.startswith("close"):
        time.sleep(0.15)
        winutil.press_combo("ctrl+w")
        _note(f"closed tab {i + 1}: {title[:50]}")
    else:
        _note(f"tab {i + 1}: {title[:50]}")
    log.info("%s tab %d: %s", "Closed" if a.startswith("close") else "Switched to", i + 1, title)
    return None  # done: the "Switching to..." line already said it, no second answer needed
