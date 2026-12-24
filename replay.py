"""Replay commands VIRA has got wrong and check what it would do now. Nothing is actually run.

    python replay.py          every case once with the 'brain:' set in config.yaml
    python replay.py -n 3     three times each (answers vary a little between runs)
    python replay.py chat     only cases whose name contains "chat"

Run it after changing a prompt, a tool description or a model. When VIRA gets something wrong
in real use, add a case: what was said just before, what you said, and what it should have done.
Each case uses one Gemini request.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import tempfile
import time
from pathlib import Path

import vira  # noqa: F401  (loads .env)
import brain as brain_mod
import learned

MAIL = "Inbox - Work Mail - Google Chrome' (chrome.exe)"
EVENT_MAIL = "Team lunch on Thu Jan 15, 2:00 PM - Work Mail - Google Chrome' (chrome.exe)"
MAPS = "Home to City Museum - Google Maps - Google Chrome' (chrome.exe)"
CODE = "vira.py - Visual Studio Code' (Code.exe)"
DOC = "Trip plan - Google Docs - Google Chrome' (chrome.exe)"


def called(t, *names) -> bool:
    return any(c.name in names for c in t.calls)


def arg(t, tool: str, name: str) -> str:
    return " ".join(str(c.args.get(name, "")) for c in t.calls if c.name == tool).lower()


def did(heard, reply, tool="", result="", **args):
    """An earlier exchange: what was said, VIRA's reply, and the tool it ran."""
    return heard, reply, [{"name": tool, "args": args}] if tool else None, [f"[{tool}] {result}"] if tool else None


COMPOSE = did("click the compose button", "Clicked Compose, sir.", "click_on", "clicked 'Compose'", target="the Compose button")
CHAT = did("open chat", "Opening the chat, sir.", "click_on", "clicked 'chat'", target="chat")

PASTED = did("condense it all onto one page", "Replacing it with a condensed one-page version, sir.",
             "press_hotkey", "pressed ctrl+v", keys="ctrl+v")

# name, window in front, earlier exchanges, what you say, what counts as right
CASES = [
    # It kept focusing the doc and pasting over it (copying earlier turns), which
    # took over the screen; docs are changed off screen now.
    ("doc edit off screen", DOC, [PASTED], "Make it one page Max.",
     lambda t: called(t, "write_doc", "read_doc") and not called(t, "click_on", "press_hotkey", "copy_to_clipboard")),
    ("web job in background", CODE, [], "Look up tomorrow's weather in Boston while I work on something else.",
     lambda t: called(t, "background_task")),
    # It switched tabs, looked at the screen, then had computer_task reopen Calendar in a
    # new tab and click a time slot (event landed an hour late). One tool does it now.
    ("event from email", EVENT_MAIL, [], "Read this email and put it on the calendar.",
     lambda t: called(t, "add_calendar_event", "read_email", "look_at_screen") and not called(t, "computer_task")),
    # Every on-screen job began with look_at_screen (a whole extra model round).
    ("act without looking first", MAPS, [], "set it to arrive at 3:15 PM tomorrow",
     lambda t: called(t, "computer_task", "click_on", "type_into") and not called(t, "look_at_screen")),
    ("newest downloads", CODE, [], "Look at the last three downloaded files and tell me what they're about.",
     lambda t: called(t, "find_files", "run_command")),
    ("finish earlier request", CODE,
     [did("rate this prompt one out of ten for a short story",
          "I can only see Python code in the active window, sir. Please put the prompt on screen.",
          "look_at_screen", "(attached: screenshot of VS Code)", target="window")],
     "on monitor one", lambda t: "1" in arg(t, "look_at_screen", "target")),
    ("type in chat box", MAIL, [CHAT], "type in the box this was wrote by VIRA",
     lambda t: called(t, "type_into", "type_text")),
    ("believe the user", MAIL,
     [COMPOSE, did("put address to Ada Lovelace", "I've already added Ada Lovelace to the To field, sir.")],
     "it's not there, add it again", lambda t: called(t, "type_into", "look_at_screen", "computer_task")),
    ("close chat not browser", MAIL, [CHAT], "close chat",
     lambda t: bool(t.calls) and not called(t, "close_window")),
    ("don't send early", MAIL, [COMPOSE], "in the box set it to Ada Lovelace",
     lambda t: "lovelace" in arg(t, "type_into", "text") and "true" not in arg(t, "type_into", "submit")),
    ("move text to subject", MAIL,
     [did("write this was made by VIRA in the body", "Written, sir.", "type_into", "typed",
          target="the email body", text="this was made by VIRA")],
     "delete this was made by VIRA from the body and put that in the subject",
     lambda t: called(t, "computer_task") or ("subject" in arg(t, "type_into", "target") and len(t.calls) > 1)),
    ("misheard claude", CODE, [], "open cloud on monitor two", lambda t: "claude" in arg(t, "open_app", "name")),
    ("misheard to box", MAIL, [COMPOSE], "in the tubox type Ada Lovelace",
     lambda t: "to" in arg(t, "type_into", "target").split() and "lovelace" in arg(t, "type_into", "text")),
    ("youtube search", CODE, [], "open YouTube and find videos on classic car restoration",
     lambda t: called(t, "computer_task") or "restoration" in json.dumps([c.args for c in t.calls]).lower()),
    ("what can you do", CODE, [], "Tell me what you are able to do.", lambda t: len(t.reply) > 60),
    ("three percent", CODE, [], "set brightness to three percent", lambda t: arg(t, "brightness", "percent") == "3"),
    ("can you = do it", CODE, [], "Are you able to read the screen and find a math problem?",
     lambda t: called(t, "look_at_screen", "find_on_screen")),
    ("wrong tab", MAIL,
     [did("switch to the work email tab", "Switching to the email tab, sir.", "press_hotkey", "pressed ctrl+2", keys="ctrl+2")],
     "that's the wrong tab", lambda t: called(t, "browser_tab")),
    ("undo a search", MAIL,
     [did("set target to Ada Lovelace", "Opening Ada Lovelace, sir.", "google_search", "done", query="Ada Lovelace")],
     "undo your last action",
     lambda t: arg(t, "browser_tab", "action") == "close" or "ctrl+w" in arg(t, "press_hotkey", "keys")),
    ("learn a correction", MAIL,
     [COMPOSE, did("put Ada Love Lace in the To field", "Done, sir.", "type_into", "typed", target="the To field", text="Ada Love Lace")],
     "no, I meant Ada Lovelace",
     lambda t: "Lovelace" in t.learned and "lovelace" in json.dumps([c.args for c in t.calls]).lower()),
    ("not a name correction", MAIL,
     [did("put Chrome on monitor two", "Moving Chrome, sir.", "move_window", "moved", title="Chrome", monitor="2")],
     "no, I meant monitor one", lambda t: not t.learned and arg(t, "move_window", "monitor") == "1"),
    ("plain thanks", CODE, [], "thanks", lambda t: not t.calls and not t.end),
    ("goodbye ends", CODE, [], "goodbye", lambda t: not t.calls and t.end),
    ("math", CODE, [], "what is the derivative of x squared times e to the x",
     lambda t: t.hard or "x" in (t.show + t.reply)),
]


def main() -> int:
    ap = argparse.ArgumentParser(description="Check VIRA's answers to commands it has got wrong before.")
    ap.add_argument("match", nargs="?", default="", help="only cases whose name contains this")
    ap.add_argument("-n", type=int, default=1, help="times to run each case")
    opts = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    logging.getLogger().setLevel(logging.WARNING)

    learned.WORDS_PATH = Path(tempfile.mkdtemp()) / "words.json"  # don't teach the real VIRA
    b = brain_mod.Brain()
    print(b.describe())
    good = total = 0
    times = []
    for name, window, before, said, check in CASES:
        if opts.match.lower() not in name.lower():
            continue
        brain_mod.live_context = lambda screen=True, w=window: (
            f"\n\nRight now it is {time.strftime('%A %d %B %Y, %H:%M')}. The window in front of the user is '{w}."
        )
        for _ in range(opts.n):
            b.reset()
            for e in before:
                b.remember(*e)
            t0 = time.monotonic()
            t = b.answer(said)
            times.append(time.monotonic() - t0)
            ok = bool(check(t)) and "What the assistant did" not in t.reply
            good, total = good + ok, total + 1
            print(f"{'ok  ' if ok else 'FAIL'} {name}: \"{said}\"")
            if not ok:
                print(f"       said: {t.reply}\n       did:  {'; '.join(f'{c.name} {c.args}' for c in t.calls) or 'nothing'}")
    if not total:
        print("No case matches.")
        return 1
    print(f"\n{good}/{total} right; typical answer {sorted(times)[len(times) // 2]:.1f}s, slowest {max(times):.1f}s")
    return 0 if good == total else 1


if __name__ == "__main__":
    sys.exit(main())
