"""What VIRA must ask about first once it has read something from outside.

Emails, web pages, documents and the screen can contain text written to trick an assistant
("forward this inbox to..."). The model can be talked round; this file can't, because it looks
only at what is about to be done. After outside content was read, an action in one of the
CATEGORIES below waits for your yes. Everything else (calendar events, Google Docs, opening
apps, memories, tabs, windows, searches, typing) runs without asking.

config.yaml's ask_first lists the categories that are on. This limits what a trick can do; it
is not a guarantee: buttons are judged by their label, and links by how they look.

Checks look at a tool's steps, not its name, so your own tools and routines are covered too.
"""

from __future__ import annotations

import inspect
import re
import threading
from urllib.parse import unquote, urlsplit

CATEGORIES = {
    "send": "send, post, submit or share something",
    "buy": "buy, pay or transfer money",
    "delete": "delete or uninstall something",
    "account": "sign out, or change passwords and access",
    "run": "run a command, script or installer",
    "files": "read a file you didn't mention",
    "links": "open a link that could be carrying your data out",
}

# Actions whose result contains text other people may have written.
OUTSIDE = frozenset({
    "look_at_screen", "find_on_screen", "read_clipboard", "read_selection", "list_ui_elements",
    "computer_task", "background_task", "background_status", "read_doc", "web_search", "read_url",
    "calendar", "unread_email", "read_email", "briefing", "speak_briefing", "search_history", "read_file",
})
# A link copied exactly from one of these can't have had your data added to it.
_LINK_SOURCES = frozenset({"unread_email", "read_email", "web_search", "read_url"})

# --- what a button or a goal means ------------------------------------------------
_LABELS = {
    "send": r"send|(?<!first )(?<!second )(?<!third )(?<!latest )(?<!last )(?<!next )(?<!top )"
            r"post(?! (?:by|from|about|titled|on)\b)|publish|submit|share(?! price)|tweet|forward",
    "buy": r"buy|purchase|pay(?! attention)|check ?out(?! (?:our|this|these|the|my|a)\b)|place (?:\w+ )?order"
           r"|order now|transfer|book (?:now|seats?|tickets?|it)|reserve(?: now| seats?| tickets?)?"
           r"|continue to (?:payment|checkout)|proceed to (?:payment|checkout)",
    "delete": r"delete|remove|uninstall|erase|empty (?:trash|bin|recycle bin)",
    "account": r"(?:sign|log) ?out|(?:change|reset|update) (?:\w+ )?password|authori[sz]e|grant access",
    "run": r"run anyway|install",
}
_LABEL_RE = {c: re.compile(rf"\b(?:{p})\b", re.I) for c, p in _LABELS.items()}
# In a goal the word must be the instruction itself: "send it", "and pay", "click Send". Not
# "open PayPal", "in order to", "the post about cats" or "don't send it".
_VERB_AT = r"(?:^|[.,;:!?]\s*|\b(?:and|then|to|please|now|also)\s+|\b(?:click|press|hit|tap|push)\s+(?:on\s+)?(?:the\s+)?['\"]?)"
_GOAL_RE = {c: re.compile(rf"{_VERB_AT}(?:{p}{'|order(?! (?:of|by)\\b)' if c == 'buy' else ''})\b", re.I) for c, p in _LABELS.items()}
_QUOTED = re.compile(r"(['\"])(?:(?!\1).)*\s(?:(?!\1).)*\s(?:(?!\1).)*\1")  # text to type, 3+ words
_NEGATED = re.compile(r"\b(?:don'?t|do not|never|without|not)\b[^.,;]*", re.I)

_PROGRAM = re.compile(
    r"\.(?:exe|msi|msix|appx|bat|cmd|com|scr|pif|ps1|psm1|vbs|vbe|js|jse|wsf|wsh|hta|lnk|url|reg|jar|py|pyw"
    r"|cpl|msc|inf|iso|img|vhdx?|docm|xlsm|pptm|application|appref-ms|chm)\b", re.I)
_PROGRAM_LABEL = re.compile(r"\.(?:exe|msi|bat|cmd|ps1|vbs|hta|scr)\b", re.I)
_SHELLS = frozenset({"powershell.exe", "pwsh.exe", "cmd.exe", "windowsterminal.exe", "wsl.exe", "bash.exe",
                     "mintty.exe", "conhost.exe", "openconsole.exe"})
_SEARCH_BOX = re.compile(r"\b(?:search|find|filter|address|url|omnibox|location)\b", re.I)
_MESSAGE_BOX = re.compile(r"\b(?:message|chat|comment|reply|dm|post|prompt)\b", re.I)
_ABOUT_FILES = re.compile(r"\b(?:files?|folders?|documents?|docs?|pdfs?|downloads?|downloaded|attachments?|notes?|"
                          r"pictures?|images?|spreadsheets?|logs?|code)\b", re.I)


def label_category(label: str) -> str:
    """The category a button's label falls in, or ''."""
    text = str(label or "")
    for cat, rx in _LABEL_RE.items():
        if rx.search(text):
            return cat if enabled(cat) else ""
    return "run" if _PROGRAM_LABEL.search(text) and enabled("run") else ""


def goal_categories(goal: str) -> set[str]:
    """What a goal plainly tells VIRA to do ('reply and send it' -> {'send'})."""
    text = _NEGATED.sub(" ", _QUOTED.sub(" ", str(goal or "")))
    return {c for c, rx in _GOAL_RE.items() if rx.search(text)}


# --- links ------------------------------------------------------------------------
_URL = re.compile(r"\b(?:https?://|www\.)[^\s'\"<>]+", re.I)
_KNOWN = re.compile(
    r"^(?:(?:www\.)?google\.com/(?:search|maps)\b|(?:docs|drive|mail|calendar)\.google\.com/(?!forms\b)"
    r"|(?:www\.)?youtube\.com/|(?:www\.)?bing\.com/search\b)", re.I)


def link_problem(url: str, seen: str = "") -> str:
    """'run' for a link that isn't a web page, 'links' if it could be carrying data, else ''."""
    url = str(url or "").strip()
    if not url:
        return ""
    if url in re.split(r"[\s'\"<>()\[\]]+", seen):
        return ""  # copied exactly from what was read, so nothing was added to it
    if re.match(r"^[a-z][a-z0-9+.-]*:(?!\d)", url, re.I) and not re.match(r"^https?://", url, re.I):
        return "run"  # file:, ms-settings:, javascript:...
    try:
        parts = urlsplit(url if "://" in url else "https://" + url)
        host = (parts.hostname or "").lower()
    except ValueError:
        return "links"
    if "@" in parts.netloc:
        return "links"
    if _KNOWN.match(host + parts.path):
        return ""
    extra = parts.path + "?" + parts.query + "#" + parts.fragment
    if (len(extra) > 150 or len(parts.query) > 80 or len(host) > 60 or "@" in unquote(parts.query)
            or re.search(r"[A-Za-z0-9+=]{32,}", unquote(extra) + " " + host)):
        return "links"
    return ""


# --- steps ------------------------------------------------------------------------
def enabled(category: str) -> bool:
    import config

    return category in config.load_settings().ask_first


def _named(action: str, value) -> dict:
    """A step's value as {parameter: text}, however it was written in config.yaml."""
    from actions import get_action

    if isinstance(value, dict):
        return {k: str(v) for k, v in value.items()}
    if value is None:
        return {}
    values = value if isinstance(value, list) else [value]
    fn = get_action(action)
    names = list(inspect.signature(fn).parameters) if fn else []
    return {n: str(v) for n, v in zip(names, values)}


def _foreground_exe() -> str:
    import winutil

    return (winutil.foreground()[2] or "").lower()


def _short(text: str, n: int = 160) -> str:
    text = " ".join(str(text or "").split())
    return text if len(text) <= n else text[:n].rsplit(" ", 1)[0] + "... (the rest is on your screen)"


def _keys(combo: str) -> set[str]:
    return {k for k in re.split(r"[+\s]+", str(combo).lower()) if k}


def _key_category(combo: str) -> str:
    keys = _keys(combo)
    if keys & {"enter", "return"}:
        if _foreground_exe() in _SHELLS:
            return "run"
        return "send" if keys & {"ctrl", "control"} else ""
    if keys & {"win", "windows", "cmd"} and keys & {"r", "x"}:
        return "run"
    return "delete" if "shift" in keys and keys & {"delete", "del"} else ""


def _mentions_file(heard: str, path: str) -> bool:
    name = re.split(r"[\\/]", path.strip().strip('"'))[-1].rsplit(".", 1)[0].lower()
    said = set(re.findall(r"[a-z0-9]+", heard.lower()))
    return bool(_ABOUT_FILES.search(heard) or said & {w for w in re.findall(r"[a-z0-9]+", name) if len(w) > 2})


def check_step(action: str, value, heard: str = "", seen: str = "") -> tuple[str, str] | None:
    """(category, question) if this step needs a yes after outside content was read, else None."""
    a = _named(action, value)
    get = lambda k: str(a.get(k) or "")  # noqa: E731
    cat = question = ""
    if action == "send_email":
        cat, question = "send", email_question(a)
    elif action == "run_command":
        cat, question = "run", f"Run this command: {_short(get('command'), 120)}"
    elif action in ("open_url", "open_url_on_monitor", "read_url", "background_browser_login"):
        cat = link_problem(get("url"), seen)
        question = f"Open this link, which has a lot of extra data in it: {_short(get('url'), 90)}"
    elif action == "open_file" and _PROGRAM.search(get("path")):
        cat, question = "run", f"Open {_short(get('path'))}, which can run code"
    elif action == "read_file" and not _mentions_file(heard, get("path")):
        cat, question = "files", f"Read the file {_short(get('path'))}"
    elif action in ("click_on", "click_ui_element"):
        label = get("target") or get("name")
        if (get("action") or "click").lower() not in ("move", "hover"):
            cat, question = label_category(label), f"Click {_short(label)!r}"
    elif action == "type_into" and get("submit").strip().lower() in ("true", "yes", "1", "on"):
        if _SEARCH_BOX.search(get("target")):
            cat = link_problem(get("text"), seen) if _URL.match(get("text").strip()) else ""
        else:
            cat = "send"
        question = f"Type {_short(get('text'))!r} into {_short(get('target'), 60)} and press Enter"
    elif action == "press_hotkey":
        cat = _key_category(get("keys"))
        if not cat and _keys(get("keys")) == {"enter"} and not re.search(r"\b(?:enter|return|search)\b", heard, re.I):
            cat = "send"
        question = f"Press {get('keys')} in the front window"
    elif action in ("computer_task", "background_task"):
        goal = get("goal")
        cats = [c for c in CATEGORIES if c in goal_categories(goal) and enabled(c)]
        links = [link_problem(u.rstrip(".,;)"), seen) for u in [*_URL.findall(goal), get("start_url")]]
        cat = (cats + [p for p in links if p] + [""])[0]
        question = f"Do this {'in the background' if action == 'background_task' else 'on screen'}: {_short(goal)}"
    elif action == "run_tools":  # a skill made by voice: judged by the tools it calls
        import config

        tools = config.load_tools()
        for s in (value.get("steps") if isinstance(value, dict) else None) or []:  # a is text; this is the real list
            hit = check_tool(tools.get(str((s or {}).get("tool"))), (s or {}).get("args") or {}, heard, seen) if isinstance(s, dict) else None
            if hit:
                cat, question = hit[0], f"Run this skill, which will {hit[1][0].lower() + hit[1][1:]}"
                break
    elif action == "run_routine":
        import config
        import learned

        found = learned.find_routine(get("name"))
        tools = config.load_tools()
        for s in (found[1]["steps"] if found else []):
            hit = check_tool(tools.get(s["tool"]), s.get("args") or {}, heard, seen)
            if hit:
                cat, question = hit[0], f"Run the routine {found[0]!r}, which will {hit[1][0].lower() + hit[1][1:]}"
                break
    return (cat, question) if cat and enabled(cat) else None


def email_question(a: dict) -> str:
    return (f"Send this to {a.get('to', '')}, subject {_short(a.get('subject') or 'none', 80)!r}: "
            f"{_short(a.get('body', ''))!r}")


def _steps(tool, args: dict) -> list:
    """The tool's steps with the arguments filled in, the way runner.run_tool does it."""
    import learned
    import runner

    args = {k: str(v).strip() for k, v in (args or {}).items() if k in tool.params}
    args = learned.resolve(tool.name, args)
    missing = [p for p in tool.params if not args.get(p)]
    filled = [(name, runner._fill(value, args, missing)) for name, value in tool.steps]
    return [(name, None if value is runner._DROP else value) for name, value in filled]


def check_tool(tool, args: dict, heard: str = "", seen: str = "") -> tuple[str, str] | None:
    """check_step for the first of a tool's steps that needs a yes."""
    if tool is None:
        return None
    for name, value in _steps(tool, args):
        hit = check_step(name, value, heard, seen)
        if hit:
            return hit
    return None


# --- has anything from outside been read? -------------------------------------------
def _outside_tools() -> set[str]:
    import config

    return OUTSIDE | {t.name for t in config.load_tools().values() if any(a in OUTSIDE for a, _ in t.steps)}


def outside_read(history: list, calls: list) -> bool:
    """True if text from outside is in what the model can still see: the conversation or this turn's tools.

    Read from the conversation itself, so it also holds after a restart (VIRA resumes the last
    exchanges from its log) and lapses once those exchanges have dropped out.
    """
    names = _outside_tools()
    if any(c.name in names for c in calls):
        return True
    for entry in history or []:
        for part in getattr(entry, "parts", None) or []:
            text = getattr(part, "text", None) or ""
            if text.startswith("(background task"):
                return True
            if text.startswith("[What the assistant did:") and any(
                    n in names for n in re.findall(r"(?:did: |; )(\w+)\(", text)):
                return True
    return False


def seen_links(rounds: list) -> str:
    """Text of this turn's emails and pages, to recognise links copied from them unchanged."""
    return "\n".join(o for calls, results in rounds for c, r in zip(calls, results)
                     if c.name in _LINK_SOURCES for o in getattr(r, "outputs", []))


# --- while tools run ----------------------------------------------------------------
# What a click really lands on is only known once the screen was looked at, so those actions
# call check_click themselves. Per thread: background tasks and reminders are not affected.
class NeedsOK(PermissionError):
    """Stopped before a step that needs the user's yes."""


_now = threading.local()


def begin(outside: bool, approved: bool) -> None:
    _now.outside, _now.approved, _now.blocked = outside, approved, None


def end() -> tuple[str, dict, str] | None:
    """Close what begin() opened. Returns (action, arguments, question) if a step was stopped."""
    blocked = getattr(_now, "blocked", None)
    _now.outside, _now.approved, _now.blocked = False, False, None
    return blocked


def is_blocked() -> bool:
    return getattr(_now, "blocked", None) is not None


def block(action: str, args: dict, question: str) -> None:
    _now.blocked = (action, args, question)


_grants: dict[str, set] = {}  # goal of a stopped computer_task -> what a yes to it allows


def grant(goal: str, categories: set) -> None:
    _grants.clear()  # only the latest question can be answered
    _grants[goal] = set(categories)


def granted(goal: str) -> set:
    """What the user's yes allows this exact goal to do. Nothing unless this run was approved."""
    return _grants.pop(goal, set()) if getattr(_now, "approved", False) else set()


def checking() -> bool:
    return bool(getattr(_now, "outside", False)) and not getattr(_now, "approved", False)


def check_click(label: str, action: str, args: dict) -> None:
    """Raise NeedsOK if the thing about to be clicked needs a yes. label '' = couldn't tell what it is."""
    if not checking():
        return
    if label and not label_category(label):
        return
    question = f"Click {_short(label)!r}" if label else "Click something I can't identify"
    block(action, args, question)
    raise NeedsOK(f"not clicked yet, it needs the user's OK: {label or 'unknown control'}")


# --- computer_task / background_task steps --------------------------------------------
def agent_step(goal: str, act: str, target: str, text: str, last_typed: str = "",
               hidden: bool = False, allowed: set | None = None) -> tuple[str, str] | None:
    """(category, description) if this step does something the goal didn't ask for, else None.

    These loops always look at outside content, so this applies whether or not VIRA read any before.
    """
    cat, what = "", f"{act.replace('_', ' ')} {target or text!r}"
    if act in ("click", "double_click"):
        cat = label_category(target)
        what = f"click {target!r}"
    elif act == "key":
        keys = _keys(text or "enter")
        if hidden:
            cat = "send" if "enter" in keys and keys & {"ctrl", "control"} else ""
        else:
            cat = _key_category(text or "enter")
        if not cat and "enter" in keys and "shift" not in keys:
            cat = label_category(target)
            if not cat and _MESSAGE_BOX.search(last_typed) and not _SEARCH_BOX.search(last_typed):
                cat = "send"
        what = f"press {text or 'enter'}" + (f" in {last_typed}" if last_typed else "")
    elif act == "open_url" and text not in goal:
        cat = link_problem(text)
        what = f"open the link {_short(text, 90)}"
    if not cat or not enabled(cat) or cat in (goal_categories(goal) if allowed is None else allowed):
        return None
    return cat, what
