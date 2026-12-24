"""VIRA without a Gemini key: whisper hears you, the patterns below pick the tool, Windows' voice answers.

Nothing leaves this PC to understand you. It knows a fixed set of commands (HELP lists them)
plus your own skills and routines by name. Questions, reading the screen and multi-step jobs
need the free key (see README.md). conversation.py uses this in place of brain.Brain, so it
has the same methods.

    python offline.py "turn it down and open youtube"    shows what it would do, without doing it
"""

from __future__ import annotations

import json
import logging
import re
import sys
import time
from datetime import datetime
from urllib.parse import quote_plus

import numpy as np

import config
import dictation
import hearing
import learned
import spelling
from brain import Call, Turn, to_wav_bytes

log = logging.getLogger("vira.offline")

HEAR_TIMEOUT_S = 20.0  # there is no backup to hand over to, so give a slow CPU time to finish

HELP = (
    "Works without a key:\n"
    "open / close / minimize / maximize an app, move it to monitor 2\n"
    "volume, mute, play, pause, next, previous, brightness\n"
    "new / next / previous / close tab, switch to the ... tab, scroll\n"
    "search for ..., take dictation, type ...\n"
    "remind me in 10 minutes to ..., list reminders\n"
    "time, date, system status, lock the computer\n"
    "your own skills and routines, by name\n\n"
    "For everything else, get a free Gemini key at aistudio.google.com/apikey,\n"
    "put it in .env and restart."
)

SITES = {
    "youtube": "https://www.youtube.com", "gmail": "https://mail.google.com", "google": "https://www.google.com",
    "github": "https://github.com", "reddit": "https://www.reddit.com", "wikipedia": "https://www.wikipedia.org",
    "netflix": "https://www.netflix.com", "amazon": "https://www.amazon.com", "google docs": "https://docs.google.com",
    "google maps": "https://maps.google.com", "google calendar": "https://calendar.google.com",
}
NUMBERS = {w: str(i) for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve".split())} | {
    "fifteen": "15", "twenty": "20", "thirty": "30", "forty": "40", "fifty": "50", "sixty": "60",
    "seventy": "70", "eighty": "80", "ninety": "90", "a hundred": "100", "one hundred": "100"}
_N = r"(\d+|" + "|".join(sorted(NUMBERS, key=len, reverse=True)) + r")"
_THIS = {"", "this", "it", "that", "window", "this window", "the window", "active"}

_POLITE = re.compile(
    r"^((hey|ok|okay|please|now|then|(can|could|would|will) you( please)?)[, ]+)+|[, ]+(please|sir|for me)$", re.I)
_DONT_SPLIT = re.compile(r"^(remind|search|google|look up|type|write)\b", re.I)


def _num(text: str) -> str:
    return NUMBERS.get(text.lower(), text)


def _title(text: str) -> str:
    text = re.sub(r"^(the|my) | (window|app)$", "", text.strip(), flags=re.I)
    return "active" if text.lower() in _THIS else text


def _open(m):
    name, monitor = m[1].strip(), _num(m[2]) if m[2] else ""
    name = re.sub(r"^(the|my) | (app|website)$", "", name, flags=re.I)
    url = SITES.get(name.lower())
    if not url and re.fullmatch(r"[\w-]+(\.[\w-]+)+", name):
        url = "https://" + name.lower()
    if url and monitor:
        call = Call("specific_monitor", {"url": url, "monitor": monitor, "fullscreen": "false"})
    elif url:
        call = Call("open_website", {"url": url})
    else:
        call = Call("open_app", {"name": name, "monitor": monitor})
    return f"Opening {name}, sir.", call


def _volume(direction: str, amount: str = "10"):
    return "Done, sir.", Call("volume", {"direction": direction, "amount": amount, "app": "system"})


def _media(command: str):
    return "Done, sir.", Call("media", {"command": command})


def _tab(action: str, target: str = ""):
    return "Done, sir.", Call("browser_tab", {"action": action, "target": target})


def _window(action: str, title: str):
    return "Done, sir.", Call("window", {"action": action, "title": _title(title)})


def _remind(when: str, message: str):
    when = re.sub(r"\ban?(?= (minute|hour|second))", "1", when.strip(), flags=re.I)
    when = re.sub(rf"\b{_N}\b", lambda m: _num(m[1]), when, flags=re.I)
    clock = re.fullmatch(r"at (\d{1,2})(?::(\d\d))?", when, re.I)
    if clock and 1 <= int(clock[1]) <= 12:  # "at 5": whichever 5 o'clock comes next, morning or afternoon
        now, minute = datetime.now(), int(clock[2] or 0)
        hours = sorted((int(clock[1]) % 12, int(clock[1]) % 12 + 12))
        hour = next((h for h in hours if (h, minute) > (now.hour, now.minute)), hours[0])
        when = f"{hour}:{minute:02}"
    when = re.sub(r"^(in|at) ", "", when, flags=re.I)
    return "I'll remind you, sir.", Call("set_reminder", {"when": when, "message": message.strip(), "repeat": "none"})


def _search(m):
    query = quote_plus(m[1].strip())
    return "Searching, sir.", Call("google_search", {"query": query})


# pattern (the whole command must match) -> what to say and the tool to call; first match wins
COMMANDS = [(re.compile(p, re.I), f) for p, f in [
    (r"what('s| is) the time|what time is it( now)?|the time|current time",
     lambda m: (f"It's {time.strftime('%I:%M %p').lstrip('0')}, sir.", None)),
    (r"what('s| is) (the |today's )?date( today)?|what day is it( today)?",
     lambda m: (f"It's {time.strftime('%A, %B')} {time.localtime().tm_mday}, sir.", None)),
    (r"(thanks|thank you)( so much| very much| a lot)?", lambda m: ("You're welcome, sir.", None)),
    (r"help|what can you do|what can i say", lambda m: ("The list is on your screen, sir.", None)),

    (rf"(?:(?:set|change|turn|put) )?(?:the )?volume (?:up |down )?(?:to |at )?{_N}(?: ?%| percent)?",
     lambda m: _volume("set", _num(m[1]))),
    (rf"(?:turn )?(?:the )?(?:volume|it|sound|music) (up|down)(?: by)?(?: {_N}(?: ?%| percent)?)?"
     rf"|turn (up|down) the (?:volume|sound|music)",
     lambda m: _volume((m[1] or m[3]).lower(), _num(m[2] or "10"))),
    (r"louder|quieter", lambda m: _volume("up" if m[0].lower() == "louder" else "down")),
    (r"(?:un)?mute(?: (?:it|the (?:volume|sound|computer)))?", lambda m: _volume("mute")),
    (rf"(?:(?:set|change|turn|put) )?(?:the )?(?:screen )?brightness (?:up |down )?(?:to |at )?{_N}(?: ?%| percent)?",
     lambda m: ("Done, sir.", Call("brightness", {"percent": _num(m[1])}))),

    (r"(?:play|pause|resume|unpause)(?: (?:it|the|this|my))?(?: (?:music|song|video))?", lambda m: _media("play_pause")),
    (r"(?:next|skip)(?: (?:the|this))?(?: (?:song|track|video))?", lambda m: _media("next")),
    (r"(?:previous|last|go back a) (?:song|track)", lambda m: _media("previous")),

    (r"(?:open )?(?:a )?new tab", lambda m: _tab("new")),
    (r"reopen (?:that|the|the last) tab", lambda m: _tab("reopen")),
    (r"(?:go to (?:the )?)?(next|previous) tab", lambda m: _tab(m[1].lower())),
    (r"close (?:this |the |that )?tab", lambda m: _tab("close")),
    (r"close (?:the )?(.+) tab", lambda m: _tab("close", m[1])),
    (rf"(?:switch|go) to tab (?:number )?{_N}", lambda m: _tab("switch", _num(m[1]))),
    (r"(?:switch|go) to (?:the )?(.+) tab", lambda m: _tab("switch", m[1])),

    (rf"(?:move|put) (.+?) (?:to|on|onto) (?:monitor|screen) (?:number )?{_N}",
     lambda m: ("Moving it, sir.", Call("move_window", {"title": _title(m[1]), "monitor": _num(m[2])}))),
    (r"(?:move|put) (.+?) (?:to|on|onto) (?:the|my) other (?:monitor|screen)",
     lambda m: ("Moving it, sir.", Call("move_window", {"title": _title(m[1]), "monitor": "next"}))),
    (r"(minimize|maximize|restore)(?: (.+))?", lambda m: _window(m[1].lower(), m[2] or "")),
    (r"snap (.+?) (?:to the )?(left|right)", lambda m: _window(f"snap_{m[2].lower()}", m[1])),
    (r"(?:switch|go) to (.+)|focus (.+)", lambda m: _window("focus", m[1] or m[2])),
    (r"close (.+)", lambda m: ("Closing it, sir.", Call("close_window", {"title": _title(m[1])}))),
    (r"scroll (up|down)(?: (a lot|more|a bit|a little))?",
     lambda m: ("Done, sir.", Call("scroll", {"direction": m[1].lower(), "amount": "15" if m[2] == "a lot" else "5"}))),

    (r"search youtube for (.+)", lambda m: ("Searching, sir.", Call("open_website", {
        "url": "https://www.youtube.com/results?search_query=" + quote_plus(m[1])}))),
    (r"(?:search(?: (?:google|the web))?(?: for)?|google|look up) (.+)", _search),
    (rf"(?:open|launch|start)(?: up)? (.+?)(?: on (?:monitor|screen) (?:number )?{_N})?", _open),
    (r"type (.+)", lambda m: ("Done, sir.", Call("type_text", {"text": m[1]}))),

    (r"remind me (in .+?|at .+?|tomorrow(?: at .+?)?) (?:to|that|about) (.+)", lambda m: _remind(m[1], m[2])),
    (r"remind me (?:to|about) (.+) (in .+|at .+|tomorrow(?: at .+)?)", lambda m: _remind(m[2], m[1])),
    (rf"set a (?:timer|reminder) for ((?:an?|{_N}) (?:second|minute|hour)s?)", lambda m: _remind(m[1], "Time's up")),
    (r"(?:list|what are|show)(?: me)? my reminders|list reminders", lambda m: ("", Call("list_reminders", {}))),
    (r"cancel (?:all )?(?:my |the )?reminders", lambda m: ("Cancelled, sir.", Call("cancel_reminder", {"text": "all"}))),

    (r"system status|how('s| is) (my|the) (pc|computer)( doing)?", lambda m: ("", Call("system_status", {}))),
    (r"lock (?:the |my )?(?:computer|pc|screen)", lambda m: ("Locking it, sir.", Call("lock_screen", {}))),
]]


def _by_name(text: str):
    """One of the user's routines, or a tool that takes no arguments (a skill, "work mode"), said by name."""
    import conversation

    name = learned.norm(re.sub(r"^(run|start|do|activate|turn on) ", "", text, flags=re.I))
    if name in learned.routines():
        return "Right away, sir.", Call("run_routine", {"name": name})
    tool = config.load_tools().get(name.replace(" ", "_"))
    if tool and not tool.params:
        call = Call(tool.name, {})
        if tool.confirm or conversation._quiet(call):
            return "Right away, sir.", call
    return None


def _one(text: str):
    text = _POLITE.sub("", config.drop_name(text.strip(" .,!?"))).strip(" .,!?")
    if not text:
        return None
    named = _by_name(text)
    if named:
        return named
    for pattern, act in COMMANDS:
        m = pattern.fullmatch(text)
        if m:
            return act(m)
    return None


def understand(said: str) -> tuple[str, list[Call]] | None:
    """(what to say, tools to run) for a command it knows, else None."""
    text = _POLITE.sub("", config.drop_name(said))
    parts = re.split(r"[,.]? and (?:then )?|[,.] then ", text)
    if len(parts) > 1 and not _DONT_SPLIT.match(text):
        found = [_one(p) for p in parts]
        if all(found):  # "open youtube and mute"; "open Salt and Pepper" stays one name
            return ("Right away, sir.", [c for _, c in found if c])
    hit = _one(said)
    return (hit[0], [hit[1]] if hit[1] else []) if hit else None


def _speakable(result) -> str:
    """A tool's result as a sentence ('' = nothing worth adding to what was already said)."""
    if not result.ok:
        why = re.sub(r"^step \d+ \(\w+\): \w+: ", "", result.error or "").split("\n")[0]
        return f"Sorry sir, that didn't work: {why[:160]}"
    out = " ".join(result.outputs)
    if result.name == "system_status":
        s = json.loads(out)
        battery = f", battery {round(s['battery_percent'])} percent" if "battery_percent" in s else ""
        return (f"Processor at {round(s['cpu_percent'])} percent, memory {round(s['memory_used_percent'])} percent, "
                f"{round(s['disk_free_gb'])} gigabytes free{battery}, sir.")
    if result.name == "list_reminders":
        return ". ".join(json.loads(out)) if out.startswith("[") else f"There are {out}, sir."
    return ""


class OfflineBrain:
    TROUBLE = "Sorry sir, I couldn't hear that. Check that whisper is installed."

    def __init__(self) -> None:
        self.history: list = []  # nothing to resume: each command stands on its own
        self._show = ""
        self._explained = False

    def describe(self) -> str:
        return f"offline, no Gemini key ({hearing.status()}; built-in commands only)"

    def transcribe(self, audio: np.ndarray, sample_rate: int) -> str:
        hearing.start()
        if not hearing.wait_ready():
            raise RuntimeError(hearing.status())
        said = hearing.transcribe(to_wav_bytes(audio, sample_rate), timeout=HEAR_TIMEOUT_S)
        if said is None:
            raise RuntimeError("whisper didn't answer")
        return spelling.fix(said)[0]

    def respond(self, audio, sample_rate, pending_summary=None, on_heard=None, on_reply=None) -> Turn:
        said = self.transcribe(audio, sample_rate)
        if not said:
            return Turn(heard="", reply="", end=False)
        if on_heard:
            on_heard(said)
        return self.answer(said, pending_summary)

    def answer(self, said: str, pending_summary: str | None = None, on_reply=None, was: str = "") -> Turn:
        import conversation

        if conversation.is_goodbye(said):
            return Turn(heard=said, reply="Goodbye, sir.", end=True)
        if dictation.START_RE.match(config.drop_name(said)):
            return Turn(heard=said, reply="", end=False)  # conversation.py starts dictation
        if pending_summary and (conversation.YES_RE.search(said) or conversation.NO_RE.search(said)):
            return Turn(heard=said, reply="", end=False)  # conversation.py reads the yes or no
        hit = understand(said)
        if hit:
            reply, calls = hit
            if "list is on your screen" in reply:
                self._show = HELP
        else:
            log.info("No built-in command matches %r.", said)
            reply, calls = "I need a Gemini key for that, sir.", []
            if not self._explained:
                reply += " It's free, and what I can do without one is on your screen."
                self._show, self._explained = HELP, True
        if not calls:
            self.remember(said, reply)
        return Turn(heard=said, reply=reply, end=False, calls=calls)

    def follow_up_turn(self, heard, rounds, allow_tools=True, already_said="", smart=False) -> Turn:
        results = [r for _, rr in rounds for r in rr]
        return Turn(heard=heard, reply=" ".join(filter(None, map(_speakable, results))), end=False)

    def remember(self, heard: str, reply: str, calls=None, results=None) -> None:
        pass  # each command stands on its own

    def last_exchange(self) -> tuple[str, str] | None:
        return None  # replies repeat ("Done, sir.") on purpose; they're never a stale copy

    def take_show(self) -> str:
        show, self._show = self._show, ""
        return show


if __name__ == "__main__":
    hit = understand(" ".join(sys.argv[1:]))
    print(hit or "not a built-in command: needs a Gemini key")
