"""What VIRA learns from you by voice: name corrections and routines.

    data/aliases.json   what you say -> what it's really called, e.g. "anti gravity" -> "Antigravity".
                        Applied to app/window names before any tool runs, and learned
                        automatically when a name fails and you correct it.
    data/routines.json  named lists of tool calls, e.g. "study mode": open Chrome on monitor 2,
                        open Cursor, mute. Saved by voice ("when I say study mode, ...") or from
                        what you just did ("save that as study mode").

    data/words.json     names of people, classes, sites... picked up from what you say: a name you
                        said that was on screen (used once you've said it twice), or one you
                        corrected ("no, I meant Lovelace"). Helps VIRA hear them later.

All are plain JSON: edit them by hand if you like.
"""

from __future__ import annotations

import difflib
import json
import logging
import re
import threading
import time
from pathlib import Path

log = logging.getLogger("vira.learned")

DATA_DIR = Path(__file__).resolve().parent / "data"
ALIASES_PATH = DATA_DIR / "aliases.json"
ROUTINES_PATH = DATA_DIR / "routines.json"
WORDS_PATH = DATA_DIR / "words.json"
MAX_WORDS = 300

# Tools whose argument names an app or window: where aliases apply and corrections are learned.
NAME_ARGS = {"open_app": "name", "close_window": "title", "window": "title", "move_window": "title"}
NOT_NAMES = {"", "active", "current", "this", "front", "it", "that"}

# A failed name followed this soon by a success with another name may be a correction.
LEARN_WINDOW_S = 120.0
# Explicit correction wording only: a bare "no" is too common ("no, close Notepad" isn't a rename).
CORRECTION_RE = re.compile(r"\b(i meant|i mean|i said|it's called|it is called|not that one|instead of)\b", re.I)

# Tools that do something (rather than look something up): what a routine can contain,
# and what "save that as a routine" picks up from the conversation.
ROUTINE_TOOLS = frozenset({
    "open_app", "open_chrome", "open_website", "google_search", "open_modrinth", "open_cursor",
    "work_mode", "specific_monitor", "media", "volume", "brightness", "window", "move_window",
    "close_window", "open_file", "press_hotkey", "type_text", "click_on", "type_into",
    "computer_task", "scroll", "copy_to_clipboard", "browser_tab", "start_dictation",
})
MAX_ROUTINE_STEPS = 20

_lock = threading.Lock()
_miss: dict[str, tuple[str, float]] = {}  # tool -> (name that failed, when)
_recent: list[dict] = []  # actions done this conversation: [{"tool", "args"}]


def norm(text: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", (text or "").lower()).split())


def _squash(text: str) -> str:
    return norm(text).replace(" ", "")


def _load(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except FileNotFoundError:
        return {}
    except (OSError, json.JSONDecodeError) as e:
        log.warning("Could not read %s: %s", path, e)
        return {}


def _save(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


# --- name aliases -------------------------------------------------------------


def aliases() -> dict[str, str]:
    return {norm(k): str(v) for k, v in _load(ALIASES_PATH).items() if norm(k) and str(v).strip()}


def add_alias(said: str, means: str) -> str:
    key, means = norm(said), (means or "").strip()
    if not key or not means or key in NOT_NAMES:
        raise ValueError("need both what you say and what it means")
    if key == norm(means):
        return f"'{said}' already means {means}"
    with _lock:
        data = _load(ALIASES_PATH)
        data = {norm(k): v for k, v in data.items()}
        data[key] = means
        _save(ALIASES_PATH, data)
    log.info("Learned name: %r -> %r", key, means)
    return f"'{key}' now means {means}"


def forget_alias(said: str) -> str:
    key = norm(said)
    with _lock:
        data = {norm(k): v for k, v in _load(ALIASES_PATH).items()}
        gone = [k for k in data if k == key or (key and key in k)]
        for k in gone:
            del data[k]
        _save(ALIASES_PATH, data)
    return ("forgot " + ", ".join(repr(k) for k in gone)) if gone else f"no saved name matches {said!r}"


def resolve(tool: str, args: dict) -> dict:
    """Swap a known alias into a tool's app/window name argument."""
    arg = NAME_ARGS.get(tool)
    value = str((args or {}).get(arg, "")) if arg else ""
    if not value:
        return args
    real = aliases().get(norm(value))
    if not real:
        return args
    log.info("Name %r -> %r (learned).", value, real)
    return {**args, arg: real}


def note_result(tool: str, args: dict, ok: bool, heard: str = "") -> str:
    """Track a tool run: remember actions for routines, learn a corrected name.

    Returns a short note if a name was learned ('learned that "math" means Photomath').
    """
    args = dict(args or {})
    with _lock:
        if ok and tool in ROUTINE_TOOLS:
            _recent.append({"tool": tool, "args": {k: str(v) for k, v in args.items() if str(v).strip()}})
            del _recent[:-MAX_ROUTINE_STEPS]
    arg = NAME_ARGS.get(tool)
    if not arg:
        return ""
    value = str(args.get(arg, "")).strip()
    if not value or norm(value) in NOT_NAMES:
        if ok:  # the next use of this tool settles an earlier miss, whatever it named
            _miss.pop(tool, None)
        return ""
    if ok and len(value.split()) <= 3:  # an app or window you use: worth hearing right next time
        import screenwords

        if screenwords.rarity(norm(value)) < 4.2:
            _save_word(value)
    now = time.monotonic()
    if not ok:
        _miss[tool] = (value, now)
        return ""
    miss = _miss.pop(tool, None)
    if not miss or now - miss[1] > LEARN_WINDOW_S or norm(miss[0]) == norm(value):
        return ""
    said = miss[0]
    a, b = _squash(said), _squash(value)
    similar = a in b or b in a or difflib.SequenceMatcher(None, a, b).ratio() >= 0.6
    # Dissimilar names count only if you said it was a correction ("no, I meant Photomath"):
    # otherwise "open Math" (fails) then "open Spotify" would teach that Math means Spotify.
    if not (similar or CORRECTION_RE.search(heard or "")):
        return ""
    try:
        add_alias(said, value)
    except ValueError:
        return ""
    return f"learned that '{norm(said)}' means {value}"


def new_conversation() -> None:
    """Forget per-conversation state (recent actions, pending misses)."""
    with _lock:
        _recent.clear()
        _miss.clear()


def recent_actions() -> list[dict]:
    with _lock:
        return [dict(s) for s in _recent]


# --- words: names to listen for -------------------------------------------------


def words() -> list[str]:
    """Learned names worth listening for: corrected ones first, then the most recently said."""
    saved = [v for v in _load(WORDS_PATH).values() if isinstance(v, dict) and v.get("word")]
    good = [v for v in saved if v.get("misheard") or v.get("count", 0) >= 2]
    good.sort(key=lambda v: (bool(v.get("misheard")), v.get("last", "")), reverse=True)
    return [v["word"] for v in good]


def _save_word(word: str, misheard: str = "") -> None:
    key = norm(word)
    with _lock:
        data = _load(WORDS_PATH)
        entry = data.setdefault(key, {"word": word, "count": 0})
        entry["count"] = entry.get("count", 0) + 1
        entry["last"] = time.strftime("%Y-%m-%d %H:%M:%S")
        if misheard:
            entry["misheard"] = list(dict.fromkeys([*entry.get("misheard", []), norm(misheard)]))[-5:]
        for k in sorted(data, key=lambda k: data[k].get("last", ""))[: max(0, len(data) - MAX_WORDS)]:
            del data[k]
        _save(WORDS_PATH, data)


def note_said(said: str, on_screen: list[str]) -> None:
    """Remember names you said that are on screen, so they're known when they aren't."""
    import screenwords

    text = f" {norm(said)} "
    for name in on_screen:
        if f" {norm(name)} " in text and screenwords.rarity(name) < 4.2:
            _save_word(name)


def learn_correction(misheard: str, meant: str, said: str, earlier: list[str], known: list[str]) -> str:
    """Save a name the user corrected. Returns a note ("learned the name Lovelace"), or '' if it doesn't hold up.

    The model proposes it; these checks stop it teaching itself nonsense: the wrong words must
    have been heard, the right ones must be a name that sounds similar, and must come from the
    user's own words or the screen.
    """
    import screenwords

    wrong, right = norm(misheard), norm(meant)
    if not wrong or not right or wrong == right or len(right.split()) > 4 or len(right) < 3:
        return ""
    if not any(f" {wrong} " in f" {norm(t)} " for t in [said, *earlier]):
        return ""
    if difflib.SequenceMatcher(None, _squash(wrong), _squash(right)).ratio() < 0.5:
        return ""
    # The screen's spelling beats the transcriber's guess.
    close = [k for k in known if difflib.SequenceMatcher(None, _squash(k), _squash(right)).ratio() >= 0.8]
    if close:
        meant = max(close, key=lambda k: difflib.SequenceMatcher(None, _squash(k), _squash(right)).ratio())
    elif f" {right} " not in f" {norm(said)} ":
        return ""
    if screenwords.rarity(norm(meant)) >= 4.2:
        return ""
    _save_word(meant.strip(), misheard)
    log.info("Learned word: %r (was heard as %r)", meant, wrong)
    return f"learned the name {meant.strip()}"


def forget_word(said: str) -> list[str]:
    key = norm(said)
    with _lock:
        data = _load(WORDS_PATH)
        gone = [k for k in data if key and (k == key or key in k.split())]
        for k in gone:
            del data[k]
        if gone:
            _save(WORDS_PATH, data)
    return gone


# --- routines -----------------------------------------------------------------


def routines() -> dict[str, dict]:
    return {norm(k): v for k, v in _load(ROUTINES_PATH).items() if isinstance(v, dict) and v.get("steps")}


def describe_step(step: dict) -> str:
    args = ", ".join(f"{k} {v}" for k, v in (step.get("args") or {}).items() if str(v).strip())
    return step["tool"].replace("_", " ") + (f" ({args})" if args else "")


def _check_steps(steps: list) -> list[dict]:
    import config

    tools = config.load_tools()
    if not isinstance(steps, list) or not steps:
        raise ValueError("a routine needs at least one step")
    if len(steps) > MAX_ROUTINE_STEPS:
        raise ValueError(f"a routine can have at most {MAX_ROUTINE_STEPS} steps")
    clean, problems = [], []
    for i, s in enumerate(steps, 1):
        if not isinstance(s, dict):
            problems.append(f"step {i} isn't an object")
            continue
        name = str(s.get("tool") or s.get("name") or "").strip()
        args = s.get("args") or {}
        tool = tools.get(name)
        if tool is None:
            problems.append(f"step {i}: no tool called {name!r}")
        elif tool.confirm:
            problems.append(f"step {i}: {name} needs a spoken OK every time, so it can't go in a routine")
        elif name not in ROUTINE_TOOLS:
            problems.append(f"step {i}: {name} only looks things up; routines are for actions")
        elif not isinstance(args, dict) or set(args) - set(tool.params):
            problems.append(f"step {i}: {name} takes {', '.join(tool.params) or 'no arguments'}")
        else:
            clean.append({"tool": name, "args": {k: str(v) for k, v in args.items() if str(v).strip()}})
    if problems:
        raise ValueError("; ".join(problems))
    return clean


def save_routine(name: str, steps: list) -> str:
    key = norm(name)
    if not key:
        raise ValueError("the routine needs a name")
    clean = _check_steps(steps)
    with _lock:
        data = {norm(k): v for k, v in _load(ROUTINES_PATH).items()}
        replaced = key in data
        data[key] = {"steps": clean, "saved": time.strftime("%Y-%m-%d %H:%M")}
        _save(ROUTINES_PATH, data)
    log.info("Saved routine %r: %s", key, clean)
    what = "; ".join(describe_step(s) for s in clean)
    return f"{'updated' if replaced else 'saved'} routine '{key}': {what}"


def find_routine(name: str) -> tuple[str, dict] | None:
    saved = routines()
    key = norm(name)
    if key in saved:
        return key, saved[key]
    for k in saved:  # "study" -> "study mode"
        if key and (key in k or k in key):
            return k, saved[k]
    close = difflib.get_close_matches(key, list(saved), n=1, cutoff=0.6)
    return (close[0], saved[close[0]]) if close else None


def delete_routine(name: str) -> str:
    found = find_routine(name)
    if not found:
        raise LookupError(f"no routine called {name!r}")
    with _lock:
        data = {norm(k): v for k, v in _load(ROUTINES_PATH).items()}
        data.pop(found[0], None)
        _save(ROUTINES_PATH, data)
    return f"deleted routine '{found[0]}'"


def prompt() -> str:
    """Learned names and routines, for Gemini's instructions."""
    parts = []
    misheard = [
        f"- '{m}' may really be {v['word']}"
        for v in _load(WORDS_PATH).values() if isinstance(v, dict) and v.get("word")
        for m in v.get("misheard", [])
    ]
    if misheard:
        parts.append("\n\nNames that were misheard before (only if it fits what they're asking):\n" + "\n".join(misheard[-30:]))
    names = aliases()
    if names:
        parts.append(
            "\n\nNames the user uses (apply them: they mean the app/window on the right):\n"
            + "\n".join(f"- '{k}' = {v}" for k, v in list(names.items())[-40:])
        )
    saved = routines()
    if saved:
        parts.append(
            "\n\nThe user's saved routines (when they say one of these names, call run_routine):\n"
            + "\n".join(f"- {k}: " + "; ".join(describe_step(s) for s in v["steps"]) for k, v in saved.items())
        )
    return "".join(parts)
