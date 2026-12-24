"""Typing rules and dictation mode.

Typing rules (checked before any typing tool runs):
  * Typing never presses Enter unless you said so (send, submit, search, press enter...).
    In a chat or email Enter means "send", and the model used to set submit=true on its own.
  * Text already typed earlier in this conversation isn't typed again unless your words
    mention it ("type in this was wrote with VIRA" re-typed "Ada Lovelase").

Dictation mode ("I'll tell you what to write", "take dictation", "type what I say"):
everything you say is typed where the cursor is, word for word, with no model in between
to rewrite, mishear or answer it. While dictating, these short phrases are commands:
    done / stop typing / stop dictation   finish (nothing is sent)
    send it / press enter / submit        press Enter, then finish
    new line / new paragraph              a line break (Shift+Enter, never "send")
    scratch that / delete that            erase the last thing typed
"""

from __future__ import annotations

import logging
import re
import threading

from actions import truthy

log = logging.getLogger("vira.dictation")

TYPING_TOOLS = ("type_into", "type_text")

# Words that mean "and press Enter / send it". Without one, Enter is never pressed.
SUBMIT_RE = re.compile(
    r"\b(send|sends|submit|enter|search|searches|look up|look for|google|post|find|go ahead and send|hit enter)\b",
    re.I,
)

_lock = threading.Lock()
_typed: list[str] = []  # what typing tools typed this conversation
_requested: dict | None = None  # set by start_dictation, picked up by the conversation loop


def _words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9']+", (text or "").lower()) if len(w) > 2}


def reset() -> None:
    global _requested
    with _lock:
        _typed.clear()
        _requested = None


def check_typing(tool: str, args: dict, heard: str) -> tuple[dict, str, str]:
    """Apply the typing rules to a typing call before it runs.

    Returns (args to use, note for the user/model or '', reason to refuse or '').
    """
    if tool not in TYPING_TOOLS:
        return args, "", ""
    args = dict(args or {})
    text = str(args.get("text", "")).strip()
    note = ""
    if tool == "type_into" and truthy(args.get("submit")):
        if not SUBMIT_RE.search(heard or ""):
            args["submit"] = "false"
            note = "typed it but didn't press Enter, since you didn't say to send or search; say 'send it' to send"
            log.info("Typing without Enter: %r didn't ask to send.", heard)
    if text:
        with _lock:
            repeat = any(text.lower() == t.lower() for t in _typed)
        if repeat and not (_words(text) & _words(heard)):
            return args, "", (
                f"not typing {text!r} again: it was already typed this conversation and the user's "
                f"words ({heard!r}) don't mention it. Ask what they want typed."
            )
    return args, note, ""


def note_typed(tool: str, args: dict, ok: bool) -> None:
    if ok and tool in TYPING_TOOLS:
        text = str((args or {}).get("text", "")).strip()
        if text:
            with _lock:
                _typed.append(text)


def request(target: str = "") -> None:
    """Ask the conversation loop to start dictating after this turn."""
    global _requested
    with _lock:
        _requested = {"target": target}


def take_request() -> dict | None:
    global _requested
    with _lock:
        req, _requested = _requested, None
    return req


# "Type in the box", "take dictation", "I'll tell you what to write": start dictating, no model guess.
START_RE = re.compile(
    r"^(ok(ay)?[, ]+)?((let me|i('ll| will)|i want to) (dictate|tell you what to (write|type|say))|"
    r"take (a )?dictation|start (dictation|dictating|typing)|dictation mode|type (what|everything) i say|"
    r"(type|write) (in|into) (the|this|that) (box|field|chat|message|email|text box|search bar|document|doc)( for me)?)"
    r"[.!?]*$", re.I)

_END = r"[.!?]*$"
STOP_RE = re.compile(
    r"^(ok(ay)?[, ]+)?(done|stop|finish(ed)?|that's (it|all)|i'm done|end|stop (typing|dictating|dictation)|"
    r"(end|finish) (dictation|dictating|typing)|done (typing|dictating))" + _END, re.I)
SEND_RE = re.compile(r"^(ok(ay)?[, ]+)?(send( it| that| this)?|submit( it)?|(press|hit) enter)" + _END, re.I)
NEWLINE_RE = re.compile(r"^(new|next) line" + _END, re.I)
PARAGRAPH_RE = re.compile(r"^new paragraph" + _END, re.I)
UNDO_RE = re.compile(r"^(scratch|delete|undo|erase|remove) (that|the last (bit|part|sentence))" + _END, re.I)


class Dictation:
    """Types what you say, word for word, until you say done or send it."""

    def __init__(self) -> None:
        self.chunks: list[str] = []  # exactly what was typed, so "scratch that" can erase it
        self.last_said = ""  # the words behind the last chunk, so a correction can replace it

    @property
    def text(self) -> str:
        return "".join(self.chunks)

    def correct(self, was: str, said: str) -> tuple[str, bool]:
        """You fixed a word on the panel: retype the last bit if that's what it was."""
        import winutil

        if self.chunks and was == self.last_said:
            winutil.press("backspace", times=len(self.chunks.pop()))
        return self.handle(said)

    def handle(self, said: str) -> tuple[str, bool]:
        """Type or obey one utterance. Returns (what to say, or '' to stay quiet; finished?)."""
        import winutil

        said = (said or "").strip()
        if not said:
            return "", False
        if STOP_RE.match(said):
            return ("Done, sir." if self.chunks else "Nothing typed, sir."), True
        if SEND_RE.match(said):
            winutil.press("enter")
            log.info("Dictation sent with Enter.")
            return "Sent, sir.", True
        if NEWLINE_RE.match(said) or PARAGRAPH_RE.match(said):
            breaks = "\n\n" if PARAGRAPH_RE.match(said) else "\n"
            winutil.type_text(breaks)
            self.chunks.append(breaks)
            self.last_said = ""
            return "", False
        if UNDO_RE.match(said):
            if not self.chunks:
                return "Nothing to scratch, sir.", False
            last = self.chunks.pop()
            self.last_said = ""
            winutil.press("backspace", times=len(last))
            return "", False
        chunk = said
        prev = self.text
        if prev and not prev.endswith(("\n", " ")):
            chunk = " " + chunk
        if prev and not prev.rstrip().endswith((".", "!", "?", "\n")) and prev.strip():
            # A pause mid-sentence: carry on in lower case ("I'll be late" + "to the meeting").
            first = said.split(" ", 1)[0]
            if first not in ("I", "I'm", "I'll", "I've", "I'd") and not first.isupper():
                chunk = chunk.replace(said[0], said[0].lower(), 1)
        winutil.type_text(chunk)
        self.chunks.append(chunk)
        self.last_said = " ".join(said.split())
        log.info("Dictated: %r", chunk)
        return "", False
